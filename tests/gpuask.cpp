// GPU reads short of GPU memory that may ask their caller's allocator for some (GpuTiffScratch::Lender), without a GPU: tests/fakecuda.cpp stands in for
// the driver and tests/fakenvcomp6.cpp for nvCOMP. Usage: gpuAskTest <folder> [<name>]: all, or those checks alone; each in a process of its own.
// Needs the environment that CMakeLists.txt gives its test. CPPTIFF_GPU_TEST_FAIL sets the library's switch here.
//   nothing   a lender that has nothing: the values, and call for call the driver's calls, of the read that asks nobody, plus one event
//   refused   the driver refuses one of the events or the stream that a question needs, once and always: the same, and nothing is freed for it
//   busy      whether the program's work on the caller's stream is done, and how long it went on: a lender that takes its time, kernels on the stream
//             and on stream 0
//   records   one event a read on the caller's stream, no question for the stream
//   own       two threads with streams of their own, on which a kernel writes the output before the read: each read waits for its own
//   parts     the number of parts told to the forecast for the read's own way is the number it then runs, for strips and tiles of many sizes
//   edge      reads with the switch off, at amounts of free memory where the parts change: as many as before a read planned its own way before it asked, and
//             where that way is the CPU no GPU buffer is asked for
//   unread    a lender that lends only for bytes that are read already: they are read first, then it is asked once more, with one offer; every other end
//   storage   a read that waited for storage teaches nothing; where a thread's waits are not counted none does, said once
//   capture   a capture of another stream by another thread, begun before the read: whole
//   none      no question: a cold file, a read with room, a pause, a lender's own read
//   context   a thread with no current context: every event is destroyed, with one
// and of a read in the block that it was lent:
//   pauses    how long the pauses after questions in vain are, by what they are kept, and what ends them
//   counted   what a question took is in the account, whatever came of it; which answers are followed by a pause
//   serve     strips, tiles, planes, a predictor, raw strips beside zstd's, two files, both layouts: every offer served at exactly its bytes, by the parts it
//             names; no call between lend and back that frees or waits; every part in its place; the block untouched once it is back; then as with 0
//   costs     what is learnt of a read: its own GPU buffers made and given back, or the block given back; the times told of every size
//   piece     beside waiting threads a read borrows with each piece with which it does alone
//   offered   an offer's ms: how long the block is out, without the asking
//   ends      the ways a read ends, by failures at given places and blocks that will not do: what back is told, how many runs, the values or 0's error
//   lost, lostused, escaped, escapedearly, unwound, hung   the same, where work may still run or an exception leaves the read
//   inuse     a read that stops after 0, 1, 2, ... copies into its block, with their work ended in time or not: told that it may still run exactly when the stand-in's own queue
//             still has work in the block; the upload in pieces, whole, and from the second part on of a read that is asked for part by part
//   grow      strips that need more of nvCOMP's memory than planned, one that fits nowhere, no memory for the kernels
//   damage    a wrong size, a mark changed, bytes changed that are not the read's: the block is back before the CPU reads a file
//   inside    a lender that reads and writes itself while another thread's read waits for its turn; another's read with room while lend waits
//   strict    CPPTIFF_GPU_STRICT=1, a lender that gives nothing or too little, strips of 7 sizes: nothing read again by the CPU
//   threads   4 and 8 threads that start while the first one's lender is asked
//   behind    work that the program queued on its stream before it lent the block: in the block, and longer than the time limit
//   once      a lender to be asked always (CPPTIFF_GPU_LEND=1) and a library with idle buffers of earlier reads
//   captured  a capture of another stream that lasts longer than the read: whole, and the buffers let go of as without it
//   band      over the free memory in steps of half a MiB: the way told is the way that runs, and a strict read that fails without a loan has asked for one
//   locks     no lock held while the lender is called; every lock of the GPU sources is in the list that this looks at
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <sys/resource.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sys/stat.h>
#include <mutex>
#include <numeric>
#include <regex>
#include <sstream>
#include <set>
#include <string>
#include <thread>
#include <time.h>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <omp.h>
#include "gpu/lendkept.h"
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "tiffio.h"
typedef unsigned long long Ptr;
typedef GpuTiffScratch S;
typedef std::chrono::steady_clock Clock;
static const uint64_t MiB = 1 << 20, X = 1024, Y = 512, Z = 64;    // (slices of 1 MiB)
static int failures = 0, checks = 0;
static void check(const bool ok, const std::string &what){
    checks++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}
// (a clock of the program's own, for checks of what the library counts as a wait and what as a cost: it stands but for 0.1 us each time that it is looked at and for what
// is slept, so that none of these times depends on how fast or how busy this machine is. The library and the stand-ins take both functions from this program)
static std::atomic<int64_t> clockNs{0};      // (0: the machine's)
extern "C" int clock_gettime(clockid_t id, struct timespec* t) noexcept {
    static const auto machine = (int(*)(clockid_t, struct timespec*))dlsym(RTLD_NEXT, "clock_gettime");
    if(id != CLOCK_MONOTONIC || !clockNs.load()) return machine(id, t);
    const int64_t ns = clockNs.fetch_add(100);
    t->tv_sec = (time_t)(ns/1000000000);
    t->tv_nsec = (long)(ns%1000000000);
    return 0;
}
extern "C" int nanosleep(const struct timespec* t, struct timespec* rest){
    static const auto machine = (int(*)(const struct timespec*, struct timespec*))dlsym(RTLD_NEXT, "nanosleep");
    if(!clockNs.load()) return machine(t, rest);
    clockNs += (int64_t)t->tv_sec*1000000000 + t->tv_nsec;
    sched_yield();
    return 0;
}
static double since(const Clock::time_point t){ return 1e3*std::chrono::duration<double>(Clock::now() - t).count(); }
static void* fn(const char* n){ static void* const l = dlopen("libcuda.so.1", RTLD_NOW); void* const p = l ? dlsym(l, n) : nullptr; if(!p){ std::printf("FAIL no stand-in's %s\n", n); std::exit(1); } return p; }
#define F(ret, name, ...) static const auto name = (ret(*)(__VA_ARGS__))fn(#name)
F(void, fake_free, uint64_t); F(void, fake_slow, int, int); F(void, fake_log, int); F(long, fake_logged, int, char*, size_t); F(void, fake_kernel, void*, double, Ptr, size_t, int);
F(void, fake_seen, void*); F(long, fake_records, void); F(long, fake_streamqueries, void); F(long, fake_eventsleft, void); F(long, fake_nocontext, void); F(void, fake_makes, int, long, long);
F(int, cuInit, unsigned); F(int, cuDevicePrimaryCtxRetain, void**, int); F(int, cuCtxSetCurrent, void*); F(int, cuMemAlloc_v2, Ptr*, size_t); F(int, cuMemFree_v2, Ptr);
F(int, cuStreamCreate, void**, unsigned); F(int, cuStreamSynchronize, void*); F(int, cuStreamBeginCapture_v2, void*, int); F(int, cuStreamEndCapture, void*, void**);
F(uint64_t, fake_used, void); F(uint64_t, fake_pinnedheld, void); F(void, fake_block, Ptr, size_t); F(void, fake_notours, Ptr, size_t, int); F(long, fake_misplaced, void); F(long, fake_inblock, void);
F(const char*, fake_wrong, void); F(void, fake_exit, long); F(void, fake_launchrefuse, long, long); F(void, fake_hang, int);
#undef F
// (nvCOMP's stand-in, which the library loads)
static void* nv(const char* n){ static void* const l = dlopen(std::getenv("CPPTIFF_NVCOMP_LIBRARY"), RTLD_NOW); void* const p = l ? dlsym(l, n) : nullptr; if(!p){ std::printf("FAIL no stand-in's %s\n", n); std::exit(1); } return p; }
#define F(ret, name, ...) static const auto name = (ret(*)(__VA_ARGS__))nv(#name)

static std::vector<uint16_t> values;
static std::string path;
static void* ctx = nullptr;
static Ptr out = 0, block = 0;
static const uint64_t blockBytes = 512*MiB, shortFree = 40*MiB;

typedef std::map<std::string, long> Calls;
static Calls calls();
// (what no read may call while a block is out)
static std::string forbidden(const Calls &c){
    std::string t;
    for(auto &x : c) for(const char* n : {"cuMemGetInfo", "cuMemAlloc", "cuMemFree", "cuMemHostAlloc", "cuMemFreeHost", "cuModuleLoad", "cuModuleUnload", "cuCtxSynchronize", "cuStreamSynchronize", "cuStreamCreate"})
        if(x.first == n || x.first.find(std::string(n)+" ") == 0) t += " "+x.first;
    return t;
}
// The lender: gives nothing, or its block for the first offer or the one named; takes ms; runs inside in its question
struct Lends : S::Lender {
    // (serve: the offer, or -1 for the first; bad: 1 a block 4 KiB too small, 2 host memory, 3 one that begins 16 bytes off, 4 taken back before the answer;
    // watches: the driver's calls while the block is out, and the block looked at. did: what was called, in order, with what back was told)
    int serve = -1, bad = 0;
    bool watches = false;
    Ptr mine = 0;
    std::string did, calledOut;
    std::function<void()> inBack;
    Ptr base() const { return mine ? mine : block; }
    // (whether the block still holds what back filled it with: nothing of the read came after)
    bool untouched() const { const unsigned char* const b = (const unsigned char*)(uintptr_t)base(); for(uint64_t i = 0; i < given; i += 61) if(b[i] != 0x77) return false; return true; }
    uint64_t given = 0, first = 0;
    double ms = 0;
    bool gives = false;
    // (unread: as one that holds up the program's other threads: while parts are left to read it says Unread, with the bytes of the offer fits, less some, or
    // with none for -1. count, rest: how many offers each question had, and its parts left to read; twice: run in the question with none left)
    bool unread = false;
    int fits = 0;
    uint64_t less = 0;
    std::vector<uint64_t> count, rest;
    std::function<void()> twice;
    // (parts: which part of the read each question with none left was for; stopAt: from which of these on it gives nothing, smallAt: which one's block is a page
    // too small; spread: each one's block as many bytes further on)
    std::vector<uint64_t> parts;
    std::vector<double> zeros;     // (what each question said that the read, or the part, takes with nothing lent)
    size_t stopAt = ~(size_t)0, smallAt = ~(size_t)0;
    uint64_t spread = 0;
    std::set<int> askers;          // (the threads that asked, each with a number of its own)
    int asked = 0, back_ = 0;
    std::vector<S::Offer> offers;
    double zeroMs = 0;
    std::function<void()> inside;
    Lends(){
        arg = this;
        lend = [](void* me, const S::Need* n, S::Piece* p) -> uint64_t {
            Lends &l = *(Lends*)me;
            l.asked++;
            static std::atomic<int> threads{0};
            static thread_local const int number = threads++;
            l.askers.insert(number);
            l.offers.assign(n->offers, n->offers + n->count);
            l.zeroMs = n->zeroMs;
            l.zeros.push_back(n->zeroMs);
            if(l.ms > 0) std::this_thread::sleep_for(std::chrono::microseconds((long)(1000*l.ms)));
            if(l.inside) l.inside();
            l.did += l.did.empty() ? "lend" : " lend";
            l.first = n->restReads;
            l.count.push_back(n->count);
            l.rest.push_back(n->restReads);
            if(l.unread && n->restReads){
                // (less than it has: 1 MiB)
                if(l.fits >= 0){ const uint64_t is = n->offers[std::min<uint64_t>((uint64_t)l.fits, n->count - 1)].bytes; p[0].bytes = is > l.less ? is - l.less : MiB; }
                l.reason = S::Unread;
                return 0;
            }
            l.parts.push_back(n->part);
            if(l.unread && l.twice) l.twice();
            if(!l.gives || !n->count || l.parts.size() > l.stopAt) return 0;
            if(l.spread) l.mine = block + (l.parts.size() - 1)*l.spread;
            if(l.parts.size() == l.smallAt + 1) l.bad = 1;
            const uint64_t k = l.serve < 0 ? 0 : std::min<uint64_t>((uint64_t)l.serve, n->count - 1);
            l.given = n->offers[k].bytes;
            static char host[4096] __attribute__((aligned(4096)));
            p[0].base = l.bad == 2 ? (void*)host : (void*)(uintptr_t)(l.base() + (l.bad == 3 ? 16 : 0));
            p[0].bytes = l.given - (l.bad == 1 ? 4096 : 0);
            if(l.watches) fake_block(l.base(), l.given);
            // (5: of another CUDA context; 6: its last page is not the lender's)
            if(l.bad == 5) fake_notours(l.base(), l.given, 0);
            if(l.bad == 6) fake_notours(l.base() + l.given - 4096, 4096, 1);
            if(l.bad == 4){
                uint64_t was = S::Untouched;
                l.claim.compare_exchange_strong(was, S::TakenByLender);
                std::memset((void*)(uintptr_t)l.base(), 0x77, l.given);
            }
            if(l.watches) fake_log(1);
            return k + 1;
        };
        back = [](void* me, uint64_t st, uint64_t why){
            Lends &l = *(Lends*)me;
            if(l.watches) l.calledOut += forbidden(calls());
            l.back_++;
            l.did += " back "+std::to_string(st)+"/"+std::to_string(why);
            if(l.inBack) l.inBack();
            if(st != S::MayRun && l.given) std::memset((void*)(uintptr_t)l.base(), 0x77, l.given);
        };
    }
};
// What a read leaves: its error, whether its values are right, and the line that the hook lendsays has it write
struct Did { bool ok = false; std::string err, line; double ms = 0;
    bool has(const char* w) const { return line.find(w) != std::string::npos; }
    double number(const char* w, const int nth = 0) const { size_t at = 0; for(int k = 0; k <= nth; k++) at = line.find(w, k ? at + 1 : 0); return at == std::string::npos ? -99 : std::atof(line.c_str() + at + std::strlen(w)); }
    std::string state() const { const size_t at = line.find("state "); return at == std::string::npos ? "" : line.substr(at, 22); }
};
static int errTo = -1;
static double pausedMs = 0;    // (the longest pause after a question in vain, as the last read that was written says)
static std::string errPath;
static std::string said(){
    static long at = 0;
    std::fflush(stderr);
    std::string t;
    if(FILE* f = std::fopen(errPath.c_str(), "r")){ std::fseek(f, at, SEEK_SET); char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, f))) t.append(b, n); at += (long)t.size(); std::fclose(f); }
    const size_t p = t.rfind(", pause ");
    if(p != std::string::npos) pausedMs = std::atof(t.c_str() + p + 8);
    return t;
}
static void afterPause(){ usleep((useconds_t)(1000*(20 + std::max(700., pausedMs)))); }
static bool right(const Ptr at){ return !std::memcmp((const void*)(uintptr_t)at, values.data(), values.size()*2); }
// (a kernel of the program's of ms on stream s, begun right before the next read's call)
static void* kernelOn = nullptr;
static double kernelMs = 0;
static void kernelNext(void* s, const double ms){ kernelOn = s; kernelMs = ms; }
static bool countAll = true;                         // whether a read's waits are counted from the process's first on
static Did read(S::Lender* l, const char* hooks, void* stream = nullptr, const uint64_t freeB = shortFree, const int threads = 2, const char* file = nullptr){
    Did d;
    fake_free(freeB);
    std::memset((void*)(uintptr_t)out, 0, Z*MiB);
    setenv("CPPTIFF_GPU_TEST_FAIL", (std::string(countAll ? "lendsays:0,countcold:1,waits:0," : "lendsays:0,countcold:1,")+hooks).c_str(), 1);
    said();
    S s;
    s.lender = l;
    if(kernelMs > 0) fake_kernel(kernelOn, kernelMs, 0, 0, 0);
    kernelMs = 0;
    const auto t = Clock::now();
    const uint8_t r = gpuReadTiff({GpuTiffRead{file ? file : path, {}, (void*)(uintptr_t)out}}, false, stream, threads, d.err, l ? &s : nullptr);
    d.ms = since(t);
    cuStreamSynchronize(stream);
    d.ok = !r && right(out);
    d.line = said();
    return d;
}
static Calls calls(){ Calls m; char n[200]; for(int i = 0; const long k = fake_logged(i, n, sizeof n); i++) m[n] = k; return m; }
static std::string differ(Calls a, const Calls &b){    // (a less b)
    for(auto &x : b) a[x.first] -= x.second;
    std::string t;
    for(auto &x : a) if(x.second) t += (t.empty() ? "" : ", ")+std::to_string(x.second)+" "+x.first;
    return t;
}
static Calls logged(S::Lender* l, const char* hooks, Did &d, void* stream = nullptr){ fake_log(1); d = read(l, hooks, stream); const Calls c = calls(); fake_log(0); return c; }
// (nvCOMP started with room for it, and buffers kept that do not hold the reads to come)
static void warm(void* stream = nullptr){ for(int i = 0; i < 3; i++){ const Did d = read(nullptr, "", stream, i ? shortFree : 4096*MiB); if(!d.ok) check(false, "a read before: "+d.err); if(!i) gpuReleaseTiffBuffers(); } }

static void nothing(){
    warm();
    Did a, b;
    const Calls none = logged(nullptr, "", a), again = logged(nullptr, "", b);
    check(a.ok && b.ok && differ(again, none).empty(), "nothing: the same read twice makes the same calls: "+differ(again, none));
    for(const char* sw : {"borrow:1", "borrow:2,sayslend:1"}){
        Lends l;
        afterPause();
        const Calls c = logged(&l, sw, a);
        check(a.ok && l.asked == 1 && l.state == S::Nothing && differ(c, none) == "1 cuEventCreate", std::string("nothing, ")+sw+": asked "+std::to_string(l.asked)+" times, state "+std::to_string(l.state)+", more: "+differ(c, none)+"; "+a.err+a.line);
        std::string o;
        bool sound = !l.offers.empty();
        for(size_t i = 0; i < l.offers.size(); i++){ o += " "+std::to_string(l.offers[i].bytes >> 20); sound = sound && l.offers[i].pieces == 1 && l.offers[i].bytes % (2*MiB) == 0 && (!i || l.offers[i].bytes < l.offers[i - 1].bytes); }
        check(sound, "nothing: offers of MiB"+o);
    }
    Lends l;
    const Calls c = logged(&l, "borrow:2,sayslend:0", a);
    check(a.ok && !l.asked && l.state == S::NotAsked && differ(c, none).empty() && a.has("as with 0"), "nothing: a forecast that says no: nobody asked, more: "+differ(c, none)+"; "+a.line);
    l.gives = true;
    afterPause();
    const Calls g = logged(&l, "borrow:2,sayslend:1", a);
    check(a.ok && l.asked == l.back_ && l.asked == 1, "nothing: a lender that gives: asked "+std::to_string(l.asked)+", given back "+std::to_string(l.back_)+", state "+std::to_string(l.state)+"; "+a.line);
}
static void refused(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    Did a, d;
    const Calls none = logged(nullptr, "", a, s);
    // (the second event of a read whose stream is empty; twice: refused always, and once)
    for(const long count : {1000000L, 1L}){
        Lends l;
        // (untimed: the first is the call's, the second the question's)
        for(const long first : {0L, 1L}){
            fake_makes(1, first, count);
            const double pause = d.line.empty() ? 0 : d.number("pause ");
            const Calls c = logged(&l, "borrow:1", d, s);
            fake_makes(1, 0, 0);
            const bool setup = first == 0 && count > 1;    // (then the slots' setup cannot have one either: that read's error, as without a lender)
            if(setup) check(!d.ok && !l.asked, "refused: every event: the read's own error ("+d.err+")");
            else check(d.ok && !l.asked && differ(c, none) == "1 cuEventCreate" && d.number("pause ") == pause,
                       "refused: event "+std::to_string(first)+(count > 1 ? " always" : " once")+": asked "+std::to_string(l.asked)+", more: "+differ(c, none)+"; "+d.err+d.line);
        }
        d = read(&l, "borrow:1", s);
        check(d.ok && l.asked == 1, "refused: asked at the next read");
    }
    // (the stream for the partner, refused beside work under way; then a read on an empty stream asks all the same)
    usleep(1000 + (long)(1000*d.number("pause ")));
    Lends l;
    fake_makes(2, 0, 1);
    kernelNext(s, 60);
    d = read(&l, "borrow:2,sayslend:1", s);
    check(d.ok && !l.asked && d.number("pause ") > 0, "refused: the stream, beside a kernel: "+d.line);
    usleep(1000 + (long)(1000*d.number("pause ")));
    d = read(&l, "borrow:2,sayslend:1", s);
    check(d.ok && l.asked == 1 && d.has("(empty)"), "refused: a question on an empty stream all the same: "+d.line);
    usleep(1000 + (long)(1000*d.number("pause ")));
    kernelNext(s, 60);
    fake_log(1);
    d = read(&l, "borrow:2,sayslend:1", s);
    check(d.ok && l.asked == 1 && calls()["cuStreamCreate"] == 1, "refused: the stream made at a later read beside a kernel: "+d.line);
    fake_log(0);
    // (now there: the event's partner, the timed event)
    usleep(300000);
    for(const long first : {0L, 1L}) for(const long count : {1000000L, 1L}){
        const double pause = d.number("pause ");
        fake_makes(0, first, count);
        const int was = l.asked;
        const Calls c = logged(&l, "borrow:1", d, s);
        fake_makes(0, 0, 0);
        check(d.ok && l.asked == was && differ(c, none).find("cuMem") == std::string::npos && d.number("pause ") == pause, "refused: timed event "+std::to_string(first)+(count > 1 ? " always" : " once")+": asked "+std::to_string(l.asked - was)+", more: "+differ(c, none)+"; "+d.err+d.line);
        d = read(&l, "borrow:1", s);
        check(d.ok && l.asked == was + 1, "refused: asked at the next read");
    }
}
static void busy(){
    for(const bool blocks : {false, true}){
        const std::string name = blocks ? "busy, a blocking stream: " : "busy: ";
        void* s = nullptr;
        cuStreamCreate(&s, blocks ? 0 : 1);
        warm(s);
        Lends l;
        l.ms = 20;
        Did d = read(&l, "borrow:1", s);
        check(d.ok && l.asked == 1 && d.number("busy ", 1) == 0 && d.has("(empty)"), name+"a lender that takes 20 ms is not the stream's work: "+d.line);
        l.ms = 0;
        const char* const on = "borrow:1";
        usleep(50000);
        double lateMost = 0;
        for(int k = 0; k < 4; k++){
            // (on stream 0, where cuStreamQuery of a blocking stream says that nothing is there)
            kernelNext(blocks ? nullptr : s, 50);
            l.asked = 0;
            d = read(&l, on, s);
            // (the read's clock starts at its first look, which comes later than the kernel by some of what went before the question, much on a busy machine)
            const double b = d.number("busy ", 1), first = 40 - std::max(0.0, d.number("before "));
            lateMost = std::max(lateMost, 40 - first);
            // (the first beside a kernel makes the stream, the second knows how long that went on, the third is told. With the second stream it is there)
            check(d.ok && !d.has("(empty)") && (k || blocks ? b > first && b < 51 : b < 0), name+"beside a kernel of 50 ms, read "+std::to_string(k)+": "+d.line);
            if(k > 1) check(d.number("busy ", 0) > 40 - lateMost, name+"told: "+std::to_string(d.number("busy ", 0)));
        }
        usleep(60000);
        d = read(&l, on, s);
        check(d.ok && d.has("(empty)") && d.number("busy ", 0) == 0, name+"empty again: "+d.line);
        cuCtxSetCurrent(ctx);
    }
}
static void records(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    for(const bool kernel : {false, true}) for(const int way : {0, 1, 2, 3}){
        Lends l;
        l.gives = way == 3;
        for(int k = 0; k < 3; k++){
            if(kernel) kernelNext(s, 5);
            fake_seen(s);
            const Did d = read(way ? &l : nullptr, way == 1 ? "borrow:0" : "borrow:1", s);
            check(d.ok && fake_records() == (way == 3 ? 2 : 1) && !fake_streamqueries() && l.asked == (way > 1 ? k + 1 : 0), std::string("records: ")+(way == 0 ? "no lender" : way == 1 ? "the switch off" : way == 2 ? "lent nothing" : "lent and given back")+(kernel ? ", a kernel there" : "")+
                  ": "+std::to_string(fake_records())+" events, "+std::to_string(fake_streamqueries())+" questions; "+d.err);
        }
    }
}
static void own(){
    warm();
    fake_free(4096*MiB);
    setenv("CPPTIFF_GPU_TEST_FAIL", "borrow:1,countcold:1", 1);
    int bad = 0, asked = 0;
    void* st[2];
    Ptr o[2];
    for(int k = 0; k < 2; k++){ cuStreamCreate(&st[k], 1); if(cuMemAlloc_v2(&o[k], Z*MiB)) check(false, "own: no memory"); }
    for(int round = 0; round < 24; round++){
        const int gap = round % 3 == 0 ? 0 : round % 3 == 1 ? 1 : 5;
        fake_free(shortFree);
        std::vector<std::thread> t;
        std::atomic<int> wrong{0}, asks{0};
        for(int k = 0; k < 2; k++) t.emplace_back([&, k]{
            cuCtxSetCurrent(ctx);
            if(k) std::this_thread::sleep_for(std::chrono::milliseconds(gap));
            // (of 50 ms on one stream and 5 on the other, so that a read that waits for the other's ends too soon)
            fake_kernel(st[k], k == round/3 % 2 ? 50 : 5, o[k], Z*MiB, 7);
            Lends l;
            l.gives = round % 2;
            S s;
            s.lender = &l;
            std::string err;
            if(gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)o[k]}}, false, st[k], 2, err, &s)) wrong += 100;
            cuStreamSynchronize(st[k]);
            wrong += !right(o[k]);
            asks += l.asked;
        });
        for(auto &x : t) x.join();
        bad += wrong; asked += asks;
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        for(int k = 0; k < 2; k++) if(!right(o[k])) bad++;
    }
    check(!bad, "own: 24 rounds of two threads, "+std::to_string(bad)+" with a kernel's bytes, "+std::to_string(asked)+" questions");
}
// What the Python wrapper asks for while the library may borrow and it has no lender yet (askShort, see pybind11_gpu_borrows): under borrow:1 and borrow:2 each
// read is in all that a caller sees or pays the one of CPPTIFF_GPU_LEND=0, of a caller that passes no scratch: its values, its line of
// CPPTIFF_GPU_PROFILE (parts, way, the library's buffers, why nothing was borrowed; less times and thread), the driver's calls and what stays held
static void wrapper(){
    warm();
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    const auto one = [&](const char* hooks, const uint64_t freeB, S* s, Calls &c, std::string &err) -> std::string {
        gpuReleaseTiffBuffers();
        fake_free(freeB);
        std::memset((void*)(uintptr_t)out, 0, Z*MiB);
        setenv("CPPTIFF_GPU_TEST_FAIL", hooks, 1);
        said();
        fake_log(1);
        const bool ok = !gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, false, nullptr, 2, err, s) && right(out);
        c = calls();
        fake_log(0);
        const std::string line = std::regex_replace(said(), std::regex("[0-9.]+ s\\b|, thread [0-9]+|[0-9]+ free-memory queries"), "");
        return std::string(ok ? "right" : "FAILED")+", held "+std::to_string(fake_used())+" and "+std::to_string(fake_pinnedheld())+" pinned; "+line;
    };
    // (that a GPU has no room is said once a process)
    { Calls c; std::string e; one("", 16*MiB, nullptr, c, e); }
    for(const uint64_t freeB : {16*MiB, 40*MiB, 88*MiB, 4096*MiB}){
        Calls none, c;
        std::string e;
        const std::string want = one("", freeB, nullptr, none, e);
        for(const char* hook : {"borrow:1", "borrow:2"}){
            S s;
            s.askShort = true;
            const std::string got = one(hook, freeB, &s, c, e);
            check(want.find("right") == 0 && want.find("borrowed: no") != std::string::npos && got == want && differ(c, none).empty() && !s.isShort && !s.used && e.empty(),
                  std::string("wrapper, ")+hook+", "+std::to_string(freeB/MiB)+" MiB free: "+got+" for "+want+", more: "+differ(c, none)+"; "+e);
        }
    }
    // (borrow:3, the way before the lender: there the read says that it is short)
    Calls c;
    std::string e;
    S s;
    s.askShort = true;
    one("borrow:3", 40*MiB, &s, c, e);
    check(s.isShort, "wrapper, borrow:3: told that the read is short");
}
// A file of n strips or tiles, each of rows x 1024 (tile: tile x tile) samples of 2 bytes, compressed as said, one a directory where rows is given
struct Sort { const char* what; uint32_t rows, tile; int n; int codec; bool planes, noise, predictor; };
static void sortFile(const std::string &p, const Sort &k, const uint32_t rows, const int n, std::vector<uint16_t> &raw){
    TIFF* const t = TIFFOpen(p.c_str(), "w");
    if(!t){ std::printf("FAIL no file\n"); std::exit(1); }
    const uint64_t each = k.tile ? (uint64_t)k.tile*k.tile : (uint64_t)rows*1024;
    std::vector<uint16_t> b(each);
    // (the strips of a slice: 4 MiB of them, or one; a slice of tiles or planes is four)
    const int per = k.tile || k.planes ? 4 : (int)std::max<uint64_t>(1, 2097152/each);
    for(int i = 0; i < n; i += per){
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, k.tile ? 2*k.tile : 1024u); TIFFSetField(t, TIFFTAG_IMAGELENGTH, k.tile ? 2*k.tile : k.planes ? rows : (uint32_t)(per*rows)); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
        TIFFSetField(t, TIFFTAG_COMPRESSION, k.codec); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        if(k.planes){ TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 4); TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_SEPARATE); }
        if(k.predictor) TIFFSetField(t, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
        if(k.tile){ TIFFSetField(t, TIFFTAG_TILEWIDTH, k.tile); TIFFSetField(t, TIFFTAG_TILELENGTH, k.tile); }
        else TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, rows);
        const size_t at = raw.size();
        raw.resize(at + per*each);
        for(int q = 0; q < per; q++){
            for(uint64_t j = 0; j < each; j++) b[j] = (uint16_t)(k.noise ? (j + 7919*(uint64_t)(i + q))*2654435761u*(j | 1) >> 13 : (j/4 + j%13)*2654435761u >> (20 + (j >> 20)%3));
            for(uint64_t j = 0; j < each; j++){
                const uint64_t to = k.tile ? ((q/2)*k.tile + j/k.tile)*2*k.tile + (q%2)*k.tile + j%k.tile : k.planes ? j*4 + q : q*each + j;
                raw[at + to] = b[j];
            }
            const tmsize_t bytes = (tmsize_t)(each*2);
            if((k.tile ? TIFFWriteEncodedTile(t, (uint32_t)q, b.data(), bytes) : TIFFWriteEncodedStrip(t, (uint32_t)q, b.data(), bytes)) < 0){ std::printf("FAIL not written\n"); std::exit(1); }
        }
        if(!TIFFWriteDirectory(t)){ std::printf("FAIL not written\n"); std::exit(1); }
    }
    TIFFClose(t);
}
static void parts(){
    warm();
    const int Z_ = COMPRESSION_ZSTD, L_ = COMPRESSION_LZW, D_ = COMPRESSION_ADOBE_DEFLATE;
    // (rows of 2 KiB: 16 are 32 KiB, 2048 are 4 MiB)
    const Sort all[] = {{"32 KiB", 16, 0, 2048, Z_, false, false, false}, {"256 KiB", 128, 0, 256, Z_, false, false, false}, {"1 MiB", 512, 0, 64, Z_, false, false, false}, {"4 MiB", 2048, 0, 16, Z_, false, false, false},
                        {"8 MiB", 4096, 0, 8, Z_, false, false, false}, {"three of 20 MiB", 10240, 0, 3, Z_, false, false, false}, {"32 and 15 MiB", 0, 0, 1, Z_, false, false, false}, {"tiles of 512 KiB", 0, 512, 128, Z_, false, false, false},
                        {"tiles of 8 MiB", 0, 2048, 8, Z_, false, false, false}, {"planes of 4 MiB", 2048, 0, 16, Z_, true, false, false}, {"4 MiB, noise", 2048, 0, 16, Z_, false, true, false}, {"4 MiB, predictor", 2048, 0, 16, Z_, false, false, true},
                        {"32 KiB, LZW", 16, 0, 2048, L_, false, false, false}, {"4 MiB, LZW", 2048, 0, 16, L_, false, false, false}, {"4 MiB, deflate", 2048, 0, 16, D_, false, false, false},
                        // (three files read at once: a kind of strip follows another only there)
                        {"zstd, deflate and stored", 0, 0, 3, Z_, false, false, false}};
    const std::string dir = path.substr(0, path.size() - 7);
    for(const Sort &k : all){
        std::vector<uint16_t> raw;
        std::vector<GpuTiffRead> rs;
        std::vector<std::string> files;
        for(int f = 0; f < (k.rows || k.tile ? 1 : k.n == 3 ? 3 : 2); f++){
            files.push_back(dir+"parts"+std::to_string(f)+".tif");
            rs.push_back({files.back(), {}, (void*)(uintptr_t)(out + raw.size()*2)});
            Sort one = k;
            if(k.n == 3) one.codec = f == 0 ? Z_ : f == 1 ? D_ : COMPRESSION_NONE;
            if(k.n == 3) sortFile(files.back(), one, f == 0 ? 37 : f == 1 ? 53 : 71, f == 0 ? 448 : f == 1 ? 160 : 28, raw);    // (rows that leave no strip aligned)
            else sortFile(files.back(), k, k.rows || k.tile ? k.rows : f ? 7680 : 16384, k.n, raw);
        }
        for(const uint64_t freeB : {16, 24, 32, 40, 48, 56, 72, 88, 104, 120}) for(const int hook : {0, 1}){
            Lends l;
            fake_free(freeB*MiB);
            std::memset((void*)(uintptr_t)out, 0, Z*MiB);
            setenv("CPPTIFF_GPU_TEST_FAIL", hook ? "lendsays:0,countcold:1,waits:0,borrow:1,sayslend:1,sized:0,shortread:0" : "lendsays:0,countcold:1,waits:0,borrow:1,sayslend:1,sized:0", 1);
            said();
            S s;
            s.lender = &l;
            std::string err;
            const bool ok = !gpuReadTiff(rs, false, nullptr, 2, err, &s) && !std::memcmp((const void*)(uintptr_t)out, raw.data(), raw.size()*2);
            Did d;
            d.line = said();
            const double told = d.number("own parts "), ran = std::atof(d.line.c_str() + std::min(d.line.size(), d.line.find("/", d.line.find("own parts ")) + 1));
            const bool toldCpu = d.has("by the CPU/"), ranCpu = d.has("/CPU, state");
            std::printf("Q %s | free %d hook %d | told %g ran %g | told %s ran %s\n", k.what, (int)freeB, hook, told, ran, toldCpu ? "CPU" : "GPU", ranCpu ? "CPU" : "GPU");
            // (0: it had room for all, or asked nothing)
            check(ok && (told == 0 || (told == ran && toldCpu == ranCpu)), std::string("parts, ")+k.what+", "+std::to_string(freeB)+" MiB free: told "+std::to_string((int)told)+", ran "+std::to_string((int)ran)+"; "+err+d.line);
        }
        for(auto &f : files) unlink(f.c_str());
    }
}
// (the numbers: of the reads of the library before this plan was made, on this stand-in)
// (32 KiB strips of zstd, 39040 KiB free: whether a read goes by the GPU is settled by the size that nvCOMP names, not by what its strips are thought to
// take, since a count that gave such a read room took up to 1.43 times as long on the GPU as the CPU does)
// (the amounts are that library's too. In each of these reads one part is under way at a time, so that one buffer for decoded strips has inFront KiB more
// than it had, for the room in front of zstd strips, see frontGap: once, not once a part, and a read with two parts under way would need it twice. With
// so much more free the parts are those of then. It is the most that a change of parts moves by: a part is cut by a share of what is free in what it
// needs, so that such a change comes 448 to 896 KiB later, and only the smallest part has to have room for all of it)
static void edge(){
    const int inFront = 1024;
    const int Z_ = COMPRESSION_ZSTD, L_ = COMPRESSION_LZW;
    struct Cell { int kib, parts; };    // (parts 0: by the CPU)
    struct Kind { Sort sort; std::vector<Cell> cells; };
    const std::vector<Kind> all{
        {{"32 KiB", 16, 0, 2048, Z_, false, false, false}, {{26880, 0}, {39040, 8}, {43264, 7}, {52480, 6}}},
        {{"tiles of 512 KiB", 0, 512, 128, Z_, false, false, false}, {{37632, 8}, {46848, 7}, {56064, 6}, {66304, 6}, {67840, 5}, {84736, 5}}},
        {{"tiles of 8 MiB", 0, 2048, 8, Z_, false, false, false}, {{39168, 0}, {81664, 4}}},
        {{"planes of 4 MiB", 2048, 0, 16, Z_, true, false, false}, {{61184, 6}, {81664, 4}, {122112, 3}}},
        {{"32 KiB, LZW", 16, 0, 2048, L_, false, false, false}, {{16128, 0}, {17152, 8}, {19712, 9}, {30464, 9}, {34560, 8}}},
        {{"4 MiB, LZW", 2048, 0, 16, L_, false, false, false}, {{17088, 16}, {17152, 8}, {17216, 8}, {17280, 8}}}};
    const auto tables = (void(*)(uint64_t))fn("fake_tables");
    setenv("CPPTIFF_GPU_LEND", "0", 1);
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    unsetenv("CPPTIFF_GPU_TEST_FAIL");
    tables(512*MiB);
    const std::string file = path.substr(0, path.size() - 7)+"edge.tif";
    for(const Kind &k : all){
        std::vector<uint16_t> raw;
        sortFile(file, k.sort, k.sort.rows, k.sort.n, raw);
        const std::vector<GpuTiffRead> rs{{file, {}, (void*)(uintptr_t)out}};
        std::string err;
        gpuReleaseTiffBuffers();
        fake_free(4096*MiB);
        if(gpuReadTiff(rs, false, nullptr, 2, err)) check(false, "edge: a read with room: "+err);
        for(const Cell &c : k.cells){
            gpuReleaseTiffBuffers();
            const int kib = c.kib + (k.sort.codec == Z_ ? inFront : 0);
            fake_free((uint64_t)kib << 10);
            std::memset((void*)(uintptr_t)out, 0, Z*MiB);
            said();
            fake_log(1);
            const bool ok = !gpuReadTiff(rs, false, nullptr, 2, err) && !std::memcmp((const void*)(uintptr_t)out, raw.data(), raw.size()*2);
            long made = 0;
            for(auto &x : calls()) if(!x.first.compare(0, 11, "cuMemAlloc ")) made += x.second;
            fake_log(0);
            const std::string line = said();
            const size_t at = line.find(" reads in ");
            const int parts = line.find("strips decoded on the host") != std::string::npos ? 0 : at == std::string::npos ? -1 : std::atoi(line.c_str() + at + 10);
            check(ok && parts == c.parts && (made > 0) == (c.parts > 0), std::string("edge, ")+k.sort.what+", "+std::to_string(kib)+" KiB free: "+std::to_string(parts)+" parts, "+std::to_string(c.parts)+" wanted, "+std::to_string(made)+" GPU buffers asked for; "+err+(parts == c.parts ? "" : line));
        }
        unlink(file.c_str());
    }
}
// Parts of one strip each, every strip bigger than the one before, one part at a time: the buffers are made once, for the biggest, as those of strips all
// as big. (70 MiB: the library before this plan was made cut the growing strips into three parts there, was refused and read by the CPU. One at a time
// they have room)
static void made(){
    warm();
    const int all[2][4] = {{4608, 5120, 5632, 6144}, {6144, 6144, 6144, 6144}};
    const std::string dir = path.substr(0, path.size() - 7);
    for(const uint64_t freeB : {60, 64, 70}){
        long n[2] = {0, 0};
        bool ok = true;
        std::string why;
        for(int equal = 0; equal < 2; equal++){
            std::vector<uint16_t> raw;
            std::vector<GpuTiffRead> rs;
            for(int f = 0; f < 4; f++){
                const std::string p = dir+"made"+std::to_string(f)+".tif";
                rs.push_back({p, {}, (void*)(uintptr_t)(out + raw.size()*2)});
                sortFile(p, Sort{"", 1, 0, 1, COMPRESSION_ZSTD, false, false, false}, (uint32_t)all[equal][f], 1, raw);
            }
            gpuReleaseTiffBuffers();
            fake_free(freeB*MiB);
            std::memset((void*)(uintptr_t)out, 0, Z*MiB);
            setenv("CPPTIFF_GPU_TEST_FAIL", "lendsays:0,countcold:1,waits:0,borrow:1,shortread:0", 1);
            said();
            Lends l;
            S s;
            s.lender = &l;
            std::string err;
            fake_log(1);
            const bool good = !gpuReadTiff(rs, false, nullptr, 2, err, &s) && !std::memcmp((const void*)(uintptr_t)out, raw.data(), raw.size()*2);
            const Calls c = calls();
            fake_log(0);
            Did d;
            d.line = said();
            for(auto &x : c) if(x.first.find("cuMemAlloc ") == 0 || x.first == "cuMemAlloc") n[equal] += x.second;
            ok = ok && good && d.has("own parts 4/4, by the GPU/GPU");
            why += "; "+err+d.line;
            for(auto &r : rs) unlink(r.fileName.c_str());
        }
        check(ok && n[0] > 0 && n[0] == n[1], "made, "+std::to_string(freeB)+" MiB free: "+std::to_string(n[0])+" buffers for strips that grow, "+std::to_string(n[1])+" for strips as big"+why);
    }
}
// Files whose slices end in a short strip, which has a whole one's room: a read asks as of any other file, and not where only the short ones are cold
static void shortLast(){
    warm();
    const std::string f = path.substr(0, path.size() - 7)+"short.tif";
    for(const uint64_t rows : {100, 400, 511}){
        TIFF* const t = TIFFOpen(f.c_str(), "w");
        bool ok = t != nullptr;
        for(uint64_t z = 0; ok && z < Z; z++){
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)rows);
            for(uint64_t y = 0; ok && y < Y; y += rows) ok = TIFFWriteEncodedStrip(t, (uint32_t)(y/rows), values.data() + (z*Y + y)*X, (tmsize_t)(std::min(rows, Y - y)*X*2)) >= 0;
            ok = ok && TIFFWriteDirectory(t);
        }
        if(t) TIFFClose(t);
        for(const bool cold : {false, true}){
            afterPause();
            Lends l;
            const Did d = read(&l, cold ? "borrow:2,sayslend:1,countcold:2" : "borrow:2,sayslend:1", nullptr, shortFree, 2, f.c_str());
            check(ok && d.ok && l.asked == !cold && d.has("not in memory, or not understood") == cold,
                  "short last strips, "+std::to_string(rows)+" rows a strip"+(cold ? ", those cold" : "")+": asked "+std::to_string(l.asked)+" times; "+d.err+d.line);
        }
        // (planned by the GPU: each part sized as it is laid out, and run as the forecast was told)
        for(const uint64_t freeB : {48, 72, 104}){
            Lends l;
            const Did d = read(&l, "borrow:1,sayslend:1,sized:0,shortread:0", nullptr, freeB*MiB, 2, f.c_str());
            const double told = d.number("own parts "), ran = std::atof(d.line.c_str() + std::min(d.line.size(), d.line.find("/", d.line.find("own parts ")) + 1));
            check(ok && d.ok && told > 0 && told == ran && d.has("by the GPU/GPU"), "short last strips, "+std::to_string(rows)+" rows a strip, "+std::to_string(freeB)+" MiB free: "+d.err+d.line);
        }
    }
    unlink(f.c_str());
}
// What a read offers is the same whether its own way is by the GPU or by the CPU: its parts by the count of what their strips take, not by the size nvCOMP
// names (3.05 times the output on this stand-in)
static void sameOffers(){
    warm();
    std::vector<S::Offer> last;
    for(const uint64_t freeB : {48, 16}){
        Lends l;
        const Did d = read(&l, "borrow:1,sayslend:1", nullptr, freeB*MiB);
        bool same = l.offers.size() > 1 && l.offers[0].bytes < (uint64_t)(3.05*(double)Z)*MiB;
        for(size_t i = 0; !last.empty() && i < std::max(last.size(), l.offers.size()); i++) same = same && last.size() == l.offers.size() && last[i].bytes == l.offers[i].bytes;
        std::string sizes;
        for(auto &o : l.offers) sizes += " "+std::to_string(o.bytes);
        check(d.ok && same && d.has(freeB == 48 ? "by the GPU/GPU" : "by the CPU/CPU"), "same offers, "+std::to_string(freeB)+" MiB free:"+sizes+"; "+d.err+d.line);
        last = l.offers;
    }
}
// The driver's answer about the free memory 50 ms late, once for the first plan of each read: not in the time taught
static void slowLook(){
    warm();
    Lends l;
    Did d;
    double took[2] = {0, 0};
    // (in turn, so that other work on the node slows both)
    for(int k = 0; k < 5; k++) for(int slow = 0; slow < 2; slow++){
        d = read(&l, slow ? "borrow:2,sayslend:0,freeslow:0" : "borrow:2,sayslend:0");
        const double t = d.number("took ") - d.number("buffers ");
        took[slow] = k ? std::min(took[slow], t) : t;
        if(slow) check(d.ok && d.number("buffers ") >= 45, "a slow look is not counted with the buffers: "+d.line);
    }
    check(took[1] < took[0] + 25, "a slow look is in the time taught: "+std::to_string(took[0])+" and "+std::to_string(took[1])+" ms; "+d.line);
    // (the same where the library gives up its own kept buffers, those of a smaller read with room, and looks again)
    for(int k = 0; k < 5; k++) for(int slow = 0; slow < 2; slow++){
        fake_free(4096*MiB);
        std::string e;
        if(gpuReadTiff({GpuTiffRead{path, {1, 8}, (void*)(uintptr_t)out}}, false, nullptr, 2, e)) check(false, "a small read before: "+e);
        d = read(&l, slow ? "borrow:2,sayslend:0,freeslow:0" : "borrow:2,sayslend:0");
        const double t = d.number("took ") - d.number("buffers ");
        took[slow] = k ? std::min(took[slow], t) : t;
        if(slow) check(d.ok && d.number("buffers ") >= 95, "the slow look after the library's own buffers were freed is not counted with the buffers: "+d.line);
    }
    check(took[1] < took[0] + 25, "the slow look after the library's own buffers were freed is in the time taught: "+std::to_string(took[0])+" and "+std::to_string(took[1])+" ms; "+d.line);
}
// What is learnt of a read goes to the end of its call: the GPU buffers that only a read without a block makes and gives back count as its time, a block given back
// as the other's; and the line has the time told of every size, the shortest first
static void costs(){
    warm();
    Lends l;
    Did d;
    const auto sum = [&](const bool own){ return d.number("end ") - d.number("buffers ") - d.number("open ") - (own ? d.number("question ") : 0); };
    // (a read that waited for its storage, as where a busy machine has put pages out to disk, teaches nothing: another one, up to 8 times)
    const auto least = [&](){ double m = 1e9; for(int k = 0; k < 4; k++){ int again = 0; do d = read(&l, "borrow:2,sayslend:0"); while(d.has("| it waited for its storage |") && ++again < 9); check(d.ok && std::fabs(d.number("learnt ") - sum(true)) < 0.01, "what is learnt is not the call to its end: "+d.line); m = std::min(m, d.number("learnt ")); } return m; };
    const double base = least();
    std::vector<double> told;
    { const size_t at = d.line.find("parts and told:"); std::istringstream in(at == std::string::npos ? "" : d.line.substr(at + 15)); std::string x; while(in >> x) told.push_back(std::atof(x.substr(x.find(':') + 1).c_str())); }
    check(told.size() > 1 && std::is_sorted(told.begin(), told.end()) && std::fabs(told[0] - d.number("lent ")) < 0.002, "the times told of "+std::to_string(told.size())+" sizes, the shortest first and in the answer: "+d.line);
    fake_slow(60, 0);
    const double made = least();
    fake_slow(0, 60);
    const double freed = least();
    fake_slow(0, 0);
    check(made > base + 50, "buffers of its own that take 60 ms each to make are not learnt: "+std::to_string(base)+" and "+std::to_string(made)+" ms; "+d.line);
    check(freed > base + 50, "buffers of its own that take 60 ms each to give back are not learnt: "+std::to_string(base)+" and "+std::to_string(freed)+" ms; "+d.line);
    l.gives = true;
    l.inBack = []{ std::this_thread::sleep_for(std::chrono::milliseconds(60)); };
    d = read(&l, "borrow:2,sayslend:1");
    check(d.ok && l.back_ == 1 && d.number("learnt ") > 60 && d.number("end ") - d.number("took ") > 60 && std::fabs(d.number("learnt ") - sum(false)) < 0.01, "a block whose giving back takes 60 ms is not learnt once: "+d.line);
}
// (the system calls that count a thread's waits: seen here on their way)
static std::atomic<long> looks{0};
extern "C" int getrusage(__rusage_who_t who, struct rusage* const to) noexcept { looks++; return (int)syscall(SYS_getrusage, who, to); }
// An offer's ms is how long the pieces are out: a loan's asking, which is in the time told, is not in it, as a lender that weighs the offer takes it off itself
static void offered(){
    warm();
    Lends l;
    double answer = 0;
    for(int i = 0; i < 4; i++){
        // (the third is given nothing, after longer than a read takes: the fourth's offers would be told below 0)
        l.gives = i != 2;
        l.ms = i == 2 ? 600 : 20;
        const Did d = read(&l, "borrow:1,sayslend:1");
        std::map<int, double> told;
        { const size_t at = d.line.find("parts and told:"); std::istringstream in(at == std::string::npos ? "" : d.line.substr(at + 15)); std::string x; while(in >> x) told[std::atoi(x.c_str())] = std::atof(x.substr(x.find(':') + 1).c_str()); }
        bool good = d.ok && l.state == (uint64_t)(i == 2 ? S::Nothing : S::Used) && !told.empty() && told.size() == l.offers.size();
        std::string w;
        size_t k = 0;
        for(const auto &x : told) if(k < l.offers.size()){
            const double is = l.offers[k++].ms, want = std::max(0.0, x.second - d.number("before ") - answer);
            good = good && std::fabs(is - want) < 0.01 && (i < 3 || is == 0);
            w += " "+std::to_string(is)+"/"+std::to_string(want);
        }
        check(good, "offered, read "+std::to_string(i)+", an asking of "+std::to_string(answer)+" ms before it:"+w+": "+d.line);
        // (and what is learnt of the loan has it once)
        if(i != 2) check(l.askMs >= 20 && std::fabs(d.number("learnt ") - (d.number("end ") - d.number("buffers ") - d.number("open "))) < 0.01, "offered: a loan's asking is not learnt with it: "+d.line);
        answer = l.askMs;
    }
    // (the second question's offer goes without the time that the lender took for the first)
    {
        Lends one;
        one.gives = one.unread = true;
        one.ms = 12;
        double first = 0;
        one.twice = [&]{ first = one.askMs; };
        const Did d = read(&one, "borrow:1,sayslend:1", nullptr, 20*MiB);
        const double is = one.offers.empty() ? 1e9 : one.offers[0].ms, most = std::max(0.0, d.number("lent ") - d.number("before ") - first);
        check(d.ok && one.state == (uint64_t)S::Used && one.count.size() == 2 && first >= 12 && is <= most + 0.05, "offered, the second question after an answer of "+std::to_string(first)+" ms: "+std::to_string(is)+" ms, "+std::to_string(most)+" at most; "+d.err+d.line);
    }
    // (with CPPTIFF_GPU_LEND=1 a loan is taken whatever its time: no lender is told how long the read takes without it, at neither question. Else it is)
    for(const bool always : {true, false}) for(const bool unread : {false, true}){
        if(!always && unread) continue;
        Lends one;
        one.gives = true;
        one.unread = unread;
        const Did d = read(&one, always ? "borrow:1,sayslend:1" : "borrow:2,sayslend:1", nullptr, unread ? 20*MiB : shortFree);    // (20 MiB: its pinned buffer holds all the strips)
        bool told = one.zeros.size() == (unread ? 2 : 1);
        std::string w;
        for(const double z : one.zeros){ told = told && (always ? z == 0 : z > 0 && std::fabs(z - d.number("zero ")) < 0.01); w += " "+std::to_string(z); }
        check(d.ok && one.state == (uint64_t)S::Used && told, std::string("offered, ")+(always ? "a loan that is taken whatever its time" : "a loan, told the time without it")+(unread ? ", at the second question" : "")+": without it"+w+"; "+d.err+d.line);
    }
}
static void storage(){
    warm();
    Lends l;
    const char* const no = "borrow:2,sayslend:0";
    int taught = 0;
    Did d;
    {
        // (reads with room, then two that are short; no wait counted before the process has met a read that asks. countAll: see read)
        countAll = false;
        long n[4];
        bool ok = true;
        std::string lines;
        for(int k = 0; k < 4; k++){ if(k == 2) gpuReleaseTiffBuffers(); looks = 0; d = read(&l, no, nullptr, k < 2 ? 1500*MiB : shortFree); n[k] = looks; ok = ok && d.ok; lines += d.line; if(k == 2) ok = ok && d.has("| the process's first read that asks |"); }
        countAll = true;
        check(ok && !n[0] && !n[1] && !n[2] && n[3] > 0 && d.has("| taught |"), "storage: "+std::to_string(n[0])+" and "+std::to_string(n[1])+" looks at the threads' waits in reads with room, "+std::to_string(n[2])+" in the first that is short, "+std::to_string(n[3])+" in the second: "+lines);
    }
    {
        // (40 reads with room after one that is short: the last of them look no more, and the next that is short, which does not know its waits, is the last that teaches nothing)
        gpuReleaseTiffBuffers();
        countAll = false;
        long early = 0, late = 0;
        bool ok = true;
        for(int k = 0; k < 40; k++){ looks = 0; ok = ok && read(&l, no, nullptr, 1500*MiB).ok; (k < 32 ? early : late) += looks; }
        gpuReleaseTiffBuffers();
        const Did one = read(&l, no), two = read(&l, no);
        countAll = true;
        check(ok && one.ok && two.ok && early > 0 && !late && one.has("| the process's first read that asks") && two.has("| taught |"), "storage: "+std::to_string(early)+" looks in the 32 reads with room after one that is short, "+
              std::to_string(late)+" in the 8 after them; the next two that are short: "+one.line+two.line);
    }
    for(int k = 0; k < 20; k++){ d = read(&l, no); taught += d.has("| taught |"); }
    check(taught >= 18, "storage: "+std::to_string(taught)+" of 20 warm reads teach: "+d.line);
    const std::string before = d.state();
    double spent = d.number("spent ");
    for(int k = 0; k < 3; k++){ d = read(&l, "borrow:2,sayslend:0,memory:0,slowread:5"); const double was = spent; spent = d.number("spent "); check(d.ok && d.has("waited for its storage") && d.state() == before && std::fabs(spent - was - d.number("zero ")) < 0.01, "storage: a read that waits: "+d.line+before+", "+std::to_string(was)+" ms of reading before"); }
    taught = 0;
    for(int k = 0; k < 20; k++){ d = read(&l, no); taught += d.has("| taught |"); }
    check(taught >= 18, "storage: "+std::to_string(taught)+" of 20 warm reads after it teach");
    // (one sleep is a sign where the folder is not in memory, see below: a thread that is done before the others is none)
    taught = 0;
    for(int k = 0; k < 20; k++){ d = read(&l, "borrow:2,sayslend:0,memory:0"); taught += d.has("| taught |"); }
    check(taught >= 18, "storage: "+std::to_string(taught)+" of 20 warm reads teach from a folder that is not in memory: "+d.line);
    // (a thread that slept once, for some us: no sign in a memory folder, one elsewhere; blocks read in: a sign everywhere)
    int inMemory = 0, elsewhere = 0, readIn = 0;
    for(int k = 0; k < 10; k++){
        inMemory += read(&l, "borrow:2,sayslend:0,memory:1,nap:5").has("| taught |");
        elsewhere += read(&l, "borrow:2,sayslend:0,memory:0,nap:5").has("| taught |");
        readIn += read(&l, "borrow:2,sayslend:0,memory:1,readin:0").has("| taught |");
    }
    check(inMemory == 10 && !elsewhere && !readIn, "storage: of 10 reads each in which a thread sleeps once "+std::to_string(inMemory)+" teach from a memory folder and "+std::to_string(elsewhere)+" from elsewhere, and "+std::to_string(readIn)+" with blocks read in");
    const std::string there = "/dev/shm/gpuask_"+std::to_string(getpid())+".tif";
    bool copied = false;
    { std::ifstream from(path, std::ios::binary); std::ofstream to(there, std::ios::binary); to << from.rdbuf(); to.close(); copied = from && to; }
    inMemory = 0;
    if(copied) for(int k = 0; k < 10; k++) inMemory += read(&l, "borrow:2,sayslend:0,nap:5", nullptr, shortFree, 2, there.c_str()).has("| taught |");
    unlink(there.c_str());
    check(!copied || inMemory == 10, "storage: "+(copied ? std::to_string(inMemory)+" of 10 such reads teach from /dev/shm" : std::string("/dev/shm not tested, the file cannot be copied there")));
}
static void uncounted(){
    warm();
    Lends l;
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    int taught = 0, words = 0;
    std::string state;
    Did d;
    for(int k = 0; k < 6; k++){
        d = read(&l, "borrow:2,sayslend:0,sleepcount:0");
        taught += d.has("| taught |");
        words += d.has("the times of reads are not learnt from");
        if(k && d.state() != state) taught += 100;
        state = d.state();
        if(k == 0) check(d.ok && words == 1, "storage: a system that does not count a thread's waits, said at the first read: "+d.line);
    }
    check(!taught && words == 1, "storage: there "+std::to_string(taught)+" of 6 teach, said "+std::to_string(words)+" times");
}
static void capture(){
    void *mine[2], *other[2];
    for(int k = 0; k < 2; k++){ cuStreamCreate(&mine[k], k ? 0 : 1); cuStreamCreate(&other[k], k ? 0 : 1); }
    warm(mine[0]);
    // (with a kernel each other time, so that the events' times are asked for too)
    for(int mode = 0; mode < 3; mode++) for(const bool blocks : {false, true}) for(const bool gives : {false, true}) for(int k = 0; k < 3; k++){
        std::atomic<int> step{0};
        bool whole = false;
        std::thread t([&]{
            cuCtxSetCurrent(ctx);
            cuStreamBeginCapture_v2(other[blocks], mode);
            step = 1;
            while(step != 2) usleep(100);
            void* g = nullptr;
            whole = !cuStreamEndCapture(other[blocks], &g) && g;
        });
        while(step != 1) usleep(100);
        Lends l;
        l.gives = gives;
        if(k) kernelNext(mine[blocks], 5);
        const Did d = read(&l, "borrow:1", mine[blocks]);
        step = 2;
        t.join();
        check(d.ok && whole && (l.asked || k), "capture, mode "+std::to_string(mode)+(blocks ? ", blocking" : "")+(gives ? ", lent" : "")+", read "+std::to_string(k)+": "+(whole ? "whole" : "spoiled")+", asked "+std::to_string(l.asked)+"; "+d.err);
    }
    // (the caller's own stream captured while it is asked nothing: begun by the program inside the read's directories cannot be shown here)
}
static void none(){
    warm();
    const char* const yes = "borrow:2,sayslend:1";
    {
        Lends l;
        Did d = read(&l, (std::string(yes)+",countcold:0").c_str());
        (void)d;
    }
    Lends l;
    setenv("CPPTIFF_GPU_TEST_FAIL", "", 1);
    Did d;
    // (cold: named first, since of two hooks of one name the first counts)
    fake_free(shortFree);
    {
        S s; s.lender = &l;
        std::string err;
        setenv("CPPTIFF_GPU_TEST_FAIL", (std::string("lendsays:0,countcold:0,")+yes).c_str(), 1);
        said();
        const uint8_t r = gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, false, nullptr, 2, err, &s);
        const std::string t = said();
        check(!r && !l.asked && t.find("looks 0, questions 0") != std::string::npos, "none: a cold file: "+t);
    }
    d = read(&l, yes, nullptr, 4096*MiB);
    gpuReleaseTiffBuffers();
    check(d.ok && !l.asked && d.has("not short") && d.has("looks 0, questions 0"), "none: a read with room: "+d.line);
    read(nullptr, "");
    int asked = 0;
    // (a question of 1 ms: pauses of 50, 100, 200, 400 and 800)
    l.ms = 1;
    const auto t = Clock::now();
    std::vector<double> at;
    while(since(t) < 1500){ l.asked = 0; d = read(&l, yes); if(l.asked) at.push_back(since(t)); asked += l.asked; if(!l.asked && !d.has("a pause")) check(false, "none: not in a pause: "+d.line); if(!l.asked && !d.has("looks 0")) check(false, "none: a look in a pause: "+d.line); }
    std::string w;
    for(const double x : at) w += " "+std::to_string((int)x);
    check(asked >= 3 && asked <= 9, "none: a lender that has nothing for 1.5 s: asked "+std::to_string(asked)+" times, at ms"+w);
    // (a lender whose question reads itself: that read asks nobody)
    Lends deep;
    Ptr o2 = 0;
    fake_free(4096*MiB);
    if(cuMemAlloc_v2(&o2, Z*MiB)) check(false, "none: no memory");
    int inner = -1, innerAsked = -1;
    deep.inside = [&]{
        Lends in; S s; s.lender = &in; std::string err;
        inner = gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)o2}}, false, nullptr, 1, err, &s);
        innerAsked = in.asked;
        if(inner) std::printf("     %s\n", err.c_str());
    };
    d = read(&deep, "borrow:1");
    check(d.ok && deep.asked == 1 && innerAsked == 0 && d.line.find("cpp-tiff lending:") == d.line.rfind("cpp-tiff lending:"), "none: a read made by a lender in its question: "+std::to_string(inner)+", asked "+std::to_string(innerAsked));
}
// The pauses, as the context keeps them: how long, by what they are kept, and what ends them
static void pauses(){
    typedef ctcuda::LendKept K;
    const double small = 30e6, same = 33e6, large = 90e6;
    const auto left = [](const K &k, const uint64_t kind, const double n){ return 1e-6*(double)(k.pauses[kind][K::sizeOf(n)].until.load() - K::now()); };
    K k;
    std::string w;
    bool right = K::sizeOf(small) == K::sizeOf(same) && K::sizeOf(small) < K::sizeOf(large) && K::sizeOf(0) == 0 && K::sizeOf(1e300) == K::sizes - 1 && !k.paused(0, large);
    for(const double ms : {50., 100., 200., 400., 800., 1600., 3200., 5000., 5000.}){
        k.inVain(0, large, 1, 1, K::now());
        const double is = left(k, 0, large);
        w += " "+std::to_string((int)std::lround(is));
        right = right && is <= ms && is > ms - 5;
    }
    check(right, "pauses: after questions in vain of 1 ms:"+w);
    check(k.paused(0, large) && !k.paused(1, large) && !k.paused(0, small), "pauses: of that allocator and that size alone");
    k.inVain(0, small, 40, 40, K::now());
    const double first = left(k, 0, small);
    check(first <= 2000 && first > 1995 && k.paused(0, same), "pauses: after a question in vain of 40 ms: "+std::to_string(first));
    k.borrowed(0, same);
    check(!k.paused(0, small) && k.paused(0, large), "pauses: a loan ends those of its size, not of a larger one");
    k.inVain(0, small, 1, 1, K::now());
    const double anew = left(k, 0, small);
    k.inVain(1, large, 1, 1, K::now());
    k.borrowed(0, large);
    check(anew <= 50 && anew > 45 && !k.paused(0, small) && !k.paused(0, large) && k.paused(1, large), "pauses: a loan ends those of smaller sizes too, that allocator's, and the next begins anew: "+std::to_string(anew));
    // (the program's other threads run)
    K o;
    o.othersRun(0, large, 1, 1);
    const bool once = o.paused(0, large);
    w.clear();
    right = !once;
    for(int i = 0; i < 4; i++){
        o.othersRun(0, large, 1, 1);
        const double is = left(o, 0, large);
        w += " "+std::to_string((int)std::lround(is));
        right = right && is <= 50 && is > 45;
    }
    check(right, "pauses: that other threads run: none after the first answer, then"+w);
    std::string anewBy;
    for(int how = 0; how < 3; how++){
        K a;
        a.othersRun(0, large, 1, 1);
        if(how == 0) a.borrowed(0, large);
        else if(how == 1) a.otherAnswer(0, large);
        else{ a.inVain(0, large, 1e-6, 1e-6, K::now()); usleep(100); }
        a.othersRun(0, large, 1, 1);
        anewBy += a.paused(0, large) ? " no" : " yes";
    }
    check(anewBy == " yes yes yes", "pauses: a loan, Unread, a question in vain: the count of those answers begins anew:"+anewBy);
    K b;
    b.inVain(0, large, 100, 100, K::now());
    b.othersRun(0, large, 1, 1);
    b.othersRun(0, large, 1, 1);
    check(left(b, 0, large) > 4990, "pauses: a longer one stays");
    // (a long question in vain: 50 times that, not 5 s; the next one's doubling stays under 5 s)
    {
        K l;
        l.inVain(0, large, 1000, 1000, K::now());
        const double lasts = left(l, 0, large);
        l.inVain(0, large, 1, 1, K::now());
        const double next = left(l, 0, large);
        l.inVain(2, large, 2000, 2000, K::now());
        const double most = left(l, 2, large);
        l.othersRun(1, large, 1000, 1000);
        l.othersRun(1, large, 1000, 1000);
        const double others = left(l, 1, large);
        l.othersRun(3, large, 2000, 2000);
        l.othersRun(3, large, 2000, 2000);
        const double othersMost = left(l, 3, large);
        check(lasts > 49990 && lasts <= 50000 && next > 4990 && next <= 5000 && others > 49990 && others <= 50000 && most > 59990 && most <= 60000 && othersMost > 59990 && othersMost <= 60000, "pauses: after a question of 1 s and one of 2 s (a minute at most) "+std::to_string(most)+" and, other threads running, "+std::to_string(othersMost)+" ms; of 1 s, a short one behind it, one of 1 s that found other threads running: "+std::to_string(lasts)+", "+std::to_string(next)+", "+std::to_string(others)+" ms");
    }
    // (eight questions that fail at once are one in vain: the pause of the longest, not doubled seven times; the next one doubles it. And a wait that was the lender's: 5 s at most)
    {
        K m;
        const int64_t began = K::now();
        m.inVain(0, large, 4, 4, began);
        const double one = left(m, 0, large);
        for(int i = 0; i < 6; i++) m.inVain(0, large, 1, 1, began);
        const double seven = left(m, 0, large);
        m.inVain(0, large, 10, 10, began);
        const double longer = left(m, 0, large);
        m.inVain(0, large, 1, 1, K::now());
        const double doubled = left(m, 0, large);
        m.inVain(1, large, 1, 3000, K::now());
        const double waited = left(m, 1, large);
        m.inVain(2, large, 200, 3000, K::now());
        const double both = left(m, 2, large);
        check(one > 190 && one <= 200 && seven > 180 && seven <= 200 && longer > 490 && longer <= 500 && doubled > 990 && doubled <= 1000 && waited > 4990 && waited <= 5000 && both > 9990 && both <= 10000,
              "pauses: a question of 4 ms, six of 1 ms and one of 10 ms that began with it, the next one; one whose lender took 3 s, one of 200 ms of its own beside that: "+
              std::to_string(one)+", "+std::to_string(seven)+", "+std::to_string(longer)+", "+std::to_string(doubled)+"; "+std::to_string(waited)+", "+std::to_string(both)+" ms");
    }
    // (large reads lent to again and again, small ones asking in vain between them: the first loan ends their pause, and they go on doubling)
    {
        K s;
        int64_t mine = 0;
        int asked = 0;
        const int64_t from = K::now();
        while(K::now() - from < (int64_t)600e6){
            s.borrowed(0, large);
            if(s.mayAsk(0, small, mine)){ asked++; s.settled(0, small, mine); s.inVain(0, small, 1, 1, K::now()); }
            usleep(500);
        }
        // (50 ms, ended; 100, 200 and 400 ms)
        const bool few = asked >= 3 && asked <= 4;
        const double last = 1e-3*s.pauses[0][K::sizeOf(small)].us.load();
        s.borrowed(0, small);
        const bool ends = s.mayAsk(0, small, mine);
        s.inVain(0, small, 1, 1, K::now());
        const double anew = left(s, 0, small);
        s.borrowed(0, large);
        check(few && last >= 200 && ends && anew > 45 && anew <= 50 && s.mayAsk(0, small, mine), "pauses: small reads nobody lends to beside large ones that are lent to: "+std::to_string(asked)+" questions in 0.6 s, the last pause "+std::to_string(last)+" ms, after a loan of their own "+std::to_string(anew));
    }
    // (as one ends, one read of eight that come at once asks; then none until its answer is there, or for as long again)
    {
        K e;
        const auto ask = [&](std::vector<int64_t> &mine){
            std::atomic<int> ready{0}, may{0};
            std::vector<std::thread> all;
            mine.assign(8, 0);
            for(int i = 0; i < 8; i++) all.emplace_back([&, i]{ ready++; while(ready < 8){} may += e.mayAsk(0, large, mine[i]); });
            for(std::thread &t : all) t.join();
            return (int)may;
        };
        std::vector<int64_t> mine, none;
        const auto over = [&]{ while(left(e, 0, large) > 0) usleep(1000); };
        std::string got = std::to_string(ask(none));
        e.inVain(0, large, 40, 40, K::now());
        got += " "+std::to_string(ask(none));
        over();
        got += " "+std::to_string(ask(mine));
        const double held = left(e, 0, large);
        got += " "+std::to_string(ask(none));
        for(int64_t &m : mine) e.settled(0, large, m);
        got += " "+std::to_string(ask(mine));
        over();
        got += " "+std::to_string(ask(mine));
        e.borrowed(0, large);
        got += " "+std::to_string(ask(none));
        check(got == "8 0 1 0 1 1 8" && held > 1000 && held <= 2000, "pauses: reads of eight at once that ask, before one, in it, as it ends, before the answer, after it, with no answer in as long again, after a loan: "+got+", held for "+std::to_string(held)+" ms");
        // (after the program's other threads ran, too)
        for(ctcuda::LendKept::Pause &p : e.pauses[0]) p.lasted.store(0);
        e.othersRun(0, large, 40, 40);
        e.othersRun(0, large, 40, 40);
        over();
        got = std::to_string(ask(mine));
        got += " "+std::to_string(ask(none));
        const double again = left(e, 0, large);
        // (an answer that comes late, another read asking by then, does not end that one's turn)
        int64_t late = 1;
        e.settled(0, large, late);
        check(got == "1 0" && again > 1000 && again <= 2000 && left(e, 0, large) > 0 && !late, "pauses: the same after the program's other threads ran: "+got+", held for "+std::to_string(again)+" ms");
    }
}
// The library's questions: which are followed by a pause, and that what each took is in the account of what borrowing may cost, whatever came of it
static void counted(){
    warm(nullptr);
    for(const int how : {0, 1, 2}){
        const std::string name = std::string("counted, ")+(how == 0 ? "nothing lent: " : how == 1 ? "the program's threads: " : "a block in host memory: ");
        Lends l;
        l.ms = 8;
        l.gives = how == 2;
        l.bad = how == 2 ? 2 : 0;
        if(how == 1) l.inside = [&l]{ l.reason = S::OthersRun; };
        const Did a = read(&l, "borrow:1");
        const Did b = read(&l, "borrow:1");
        const double more = b.number("lost ") - a.number("lost "), took = b.number("question "), pause = b.number("pause ") - a.number("pause ");
        // (all of the question, the block's way back too)
        check(a.ok && b.ok && l.asked == 2 && more >= 8 + l.backMs && std::fabs(more - took) < 0.5, name+"booked "+std::to_string(more)+" ms of "+std::to_string(took)+": "+b.line);
        check(how == 1 ? pause == 0 : pause > 0, name+"the pause grown by "+std::to_string(pause)+" ms");
    }
    // (the end of the lender's thread belongs to the question: here one with 30 ms to tidy up)
    {
        Lends l;
        l.inside = []{ struct Tidies { ~Tidies(){ usleep(30000); } }; static thread_local std::unique_ptr<Tidies> slow; if(!slow) slow.reset(new Tidies); };
        const Did a = read(&l, "borrow:1");
        const Did b = read(&l, "borrow:1");
        const double more = b.number("lost ") - a.number("lost ");
        check(a.ok && b.ok && l.asked == 2 && more >= 30 && b.number("pause ") >= 1500, "counted, the end of the lender's thread: booked "+std::to_string(more)+" ms: "+b.line);
    }
    // (a read that fails with a block that it has not used yet: made again without one, and the question was in vain)
    {
        Lends l;
        l.ms = 8;
        l.gives = true;
        const Did a = read(&l, "borrow:1");
        const Did b = read(&l, "borrow:1,lent:0");
        const double more = b.number("lost ") - a.number("lost ");
        check(a.ok && b.ok && l.asked == 2 && l.state == S::Unused && more >= 8 && b.number("pause ") >= 400, "counted, a failure before the block is used: booked "+std::to_string(more)+" ms, state "+std::to_string(l.state)+": "+b.line);
    }
    // (a pause without end, for tests)
    {
        Lends l;
        l.gives = true;
        // (a loan first: no pause of the context's own is left)
        const Did loan = read(&l, "borrow:1");
        l.asked = 0;
        const Did a = read(&l, "borrow:2,sayslend:1,paused:0");
        check(loan.ok && loan.number("pause ") == 0 && a.ok && l.asked == 0 && a.has("a pause") && l.state == S::NotAsked && l.reason == S::NoRoom, "counted, a pause that never ends: "+a.line);
    }
    // (asked by the forecast's leave: a read whose pause is not over does not ask)
    for(const bool other : {false, true}){
        {
            Lends gives;
            gives.gives = true;
            const Did d = read(&gives, "borrow:1");
            check(d.ok && gives.state == S::Used && d.number("pause ") == 0, "counted: a loan ends the pauses: "+d.line);
        }
        Lends l;
        l.ms = 20;
        uint64_t why = S::OthersRun;
        l.inside = [&]{ l.reason = why; };
        std::string w;
        for(int i = 0; i < 4; i++){
            const int was = l.asked;
            if(other) why = i == 1 ? S::Unread : S::OthersRun;
            const Did d = read(&l, "borrow:2,sayslend:1");
            w += l.asked > was ? " asked" : d.has("a pause") && l.state == S::NotAsked && l.reason == S::OthersRun ? " paused" : " neither";
        }
        check(w == (other ? " asked asked asked asked" : " asked asked paused paused"), std::string("counted: other threads run")+(other ? ", another answer the second time:" : ":")+w);
    }
    // (a pause is over, and the read that may ask then does not, the forecast against it: the next one may, at once)
    {
        Lends gives;
        gives.gives = true;
        read(&gives, "borrow:1");
        Lends l;
        l.ms = 4;
        const Did a = read(&l, "borrow:2,sayslend:1");
        usleep((useconds_t)(1e3*a.number("pause ")) + 5000);
        const Did b = read(&l, "borrow:2,sayslend:0");
        const int was = l.asked;
        const Did d = read(&l, "borrow:2,sayslend:1");
        check(a.ok && b.ok && d.ok && a.number("pause ") >= 200 && was == 1 && !b.has("a pause") && l.asked == 2, "counted: the read after one that did not ask as the pause ended: asked "+std::to_string(l.asked)+": "+b.line+d.line);
    }
    // (the lender of CPPTIFF_GPU_LEND=1 waits as well, but not for a read that would fail without memory)
    {
        Lends gives;
        gives.gives = true;
        read(&gives, "borrow:1");
        Lends l;
        l.when = S::AskAlways;
        l.ms = 20;
        std::string w;
        for(int i = 0; i < 3; i++){
            const int was = l.asked;
            const Did d = read(&l, "borrow:2,sayslend:1");
            w += !d.ok ? " failed" : l.asked > was ? " asked" : d.has("a pause") && l.state == S::NotAsked && l.reason == S::NoRoom ? " paused" : " neither";
        }
        check(w == " asked paused paused", "counted: a lender to be asked always, after a question in vain:"+w);
        setenv("CPPTIFF_GPU_STRICT", "1", 1);
        l.gives = true;
        const Did d = read(&l, "borrow:2,sayslend:1,paused:0", nullptr, MiB);
        setenv("CPPTIFF_GPU_STRICT", "0", 1);
        check(d.ok && l.asked == 2 && l.state == S::Used, "counted: in a pause, a read that would fail without memory asks: asked "+std::to_string(l.asked)+", state "+std::to_string(l.state)+": "+d.err+d.line);
    }
    // (what a lender is told of a read whose question was put off, and of one with room)
    Lends l;
    l.ms = 20;
    l.gives = true;
    Did d = read(&l, "borrow:1");    // (a loan: no pause is left)
    l.gives = false;
    l.asked = 0;
    d = read(&l, "borrow:2,sayslend:1");
    const bool first = l.asked == 1 && l.state == S::Nothing && l.reason == S::NoReason;
    d = read(&l, "borrow:2,sayslend:1");
    check(first && d.ok && l.asked == 1 && d.has("a pause") && l.state == S::NotAsked && l.reason == S::NoRoom, "counted: put off after a question in vain: state "+std::to_string(l.state)+", reason "+std::to_string(l.reason)+": "+d.line);
    l.reason = S::NoRoom;
    d = read(&l, "borrow:2,sayslend:1", nullptr, 4096*MiB);
    gpuReleaseTiffBuffers();
    check(d.ok && l.asked == 1 && d.has("not short") && l.state == S::NotAsked && l.reason == S::NoReason, "counted: a read with room: state "+std::to_string(l.state)+", reason "+std::to_string(l.reason)+": "+d.line);
}
// A file exchanged for a larger or a smaller one between the caller's look, which made the output, and the library's: the read ends in an error with nothing
// written, neither into the output nor into memory lent for it, before the read or at its question, and no block stays out; the read after it is right
static void exchanged(){
    warm();
    std::vector<uint16_t> raw;
    const std::string named = std::string(path)+".named", larger = std::string(path)+".larger", smaller = std::string(path)+".smaller";
    sortFile(larger, Sort{"", 16, 0, 1, COMPRESSION_ZSTD, false, false, false}, 16, (int)(Z*MiB/32768) + 256, raw);
    raw.clear();
    sortFile(smaller, Sort{"", 16, 0, 1, COMPRESSION_ZSTD, false, false, false}, 16, (int)(Z*MiB/32768) - 256, raw);
    Ptr wide = 0;
    fake_free(4096*MiB);
    if(cuMemAlloc_v2(&wide, (Z + 16)*MiB)) check(false, "exchanged: no memory");
    const std::vector<uint64_t> sizes{Z*MiB};
    const auto untouched = [](const Ptr p, const uint64_t n){ const uint8_t* const b = (const uint8_t*)(uintptr_t)p; return *b == 0x5A && !std::memcmp(b, b + 1, n - 1); };
    const uint64_t held = fake_used();
    for(const bool before : {false, true}) for(const std::string &now : {larger, smaller, std::string(path)}){
        unlink(named.c_str());
        if(symlink(now.c_str(), named.c_str())) check(false, "exchanged: no link");
        std::memset((void*)(uintptr_t)wide, 0x5A, (Z + 16)*MiB);
        std::memset((void*)(uintptr_t)block, 0x5A, blockBytes);
        Lends l;
        l.gives = true;
        S s;
        if(before){ s.base = (void*)(uintptr_t)block; s.bytes = blockBytes; }
        else s.lender = &l;
        setenv("CPPTIFF_GPU_TEST_FAIL", "countcold:1,borrow:1", 1);
        fake_free(shortFree);
        std::string err;
        const bool ok = !gpuReadTiff({GpuTiffRead{named, {}, (void*)(uintptr_t)wide}}, false, nullptr, 2, err, &s, &sizes);
        const bool same = now == path, lent = !untouched(block, blockBytes);
        check((same ? ok && right(wide) && lent && (before || l.asked == 1) : !ok && err.find("was changed while it was read") != std::string::npos && untouched(wide, (Z + 16)*MiB) && !lent && !l.asked) && l.asked == l.back_ && fake_used() == held,
              std::string("exchanged, ")+(before ? "a block lent before the read, " : "a lender, ")+(same ? "the same file" : now == larger ? "a larger one" : "a smaller one")+": asked "+std::to_string(l.asked)+", given back "+std::to_string(l.back_)+
              (lent ? ", the block written" : ", the block untouched")+", "+std::to_string((long long)(fake_used() - held))+" bytes more held; "+err);
    }
    cuMemFree_v2(wide);
    for(const std::string &f : {named, larger, smaller}) unlink(f.c_str());
}
static void context(){
    warm();
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    read(nullptr, "", s);
    const long was = fake_eventsleft();
    fake_nocontext();
    std::thread([&]{
        cuCtxSetCurrent(nullptr);
        for(int k = 0; k < 6; k++){
            Lends l;
            l.gives = k % 2;
            if(k > 2) kernelNext(s, 10);
            const Did d = read(&l, "borrow:1", s);
            if(!d.ok) check(false, "context: "+d.err);
        }
    }).join();
    check(fake_eventsleft() == was && !fake_nocontext(), "context: 6 reads of a thread with none: "+std::to_string(fake_eventsleft() - was)+" events left");
}

// Files of other kinds, made as they are needed: rows a strip, or tiles of tile; planes: 3 samples in planes; predictor; raw: every n-th slice stored as it is;
// slices of X x Y x 2 bytes
struct Kind { uint32_t rows, tile; int samples; bool predictor; int raw; uint64_t z, dense = 0, noise = 0; int level = 0; uint32_t rowsDense = 0; bool chunky = false, eight = false, deflate = false; };
// (dense: from that slice on, 0 for none, every value one of its own, which zstd stores in blocks of many literals; noise: before that slice
// nothing but noise, which it stores as it is; rowsDense: as dense, in each slice from that row on; chunky: strips with the samples of a pixel side by side;
// eight: tiles of one sample of 8 bits, the lower half of those values)
static uint16_t valueOf(const Kind &k, const uint64_t z, const uint64_t q, const uint64_t i){
    const uint16_t v = values[((z + q*7) % Z)*X*Y + i];
    const uint64_t r = (z*X*Y + i + 1)*0x9E3779B97F4A7C15ull;
    if(z < k.noise) return (uint16_t)((r ^ (r >> 29))*0xBF58476D1CE4E5B9ull >> 40);
    return (k.dense && z >= k.dense) || (k.rowsDense && i >= k.rowsDense*X) ? (uint16_t)(v ^ ((i*2654435761u ^ (z*40503u)) >> 13 & 0x3ff)) : v;
}
static std::string folder;
static std::string make(const Kind &k, const int number){
    const std::string name = folder+"/ask_"+std::to_string(getpid())+"_"+std::to_string(number)+".tif";
    TIFF* const t = TIFFOpen(name.c_str(), "w");
    bool ok = t != nullptr;
    std::vector<uint16_t> tile, slice(X*Y);
    for(uint64_t z = 0; ok && z < k.z; z++){
        const bool raw = k.raw && z % (uint64_t)k.raw == 0;
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, k.eight ? 8 : 16); TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, k.samples);
        TIFFSetField(t, TIFFTAG_PLANARCONFIG, k.samples > 1 && !k.chunky ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
        TIFFSetField(t, TIFFTAG_COMPRESSION, raw ? COMPRESSION_NONE : k.deflate ? COMPRESSION_ADOBE_DEFLATE : COMPRESSION_ZSTD); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        if(k.predictor && !raw) TIFFSetField(t, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
        if(k.level && !raw) TIFFSetField(t, TIFFTAG_ZSTD_LEVEL, k.level);
        if(k.tile){ TIFFSetField(t, TIFFTAG_TILEWIDTH, k.tile); TIFFSetField(t, TIFFTAG_TILELENGTH, k.tile); }
        else TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, k.rows);
        if(k.chunky){
            std::vector<uint16_t> strip((size_t)k.rows*X*k.samples);
            for(uint32_t y = 0; ok && y < Y; y += k.rows){
                for(uint64_t i = 0; i < k.rows*X; i++) for(int q = 0; q < k.samples; q++) strip[i*k.samples + q] = valueOf(k, z, (uint64_t)q, y*X + i);
                ok = TIFFWriteEncodedStrip(t, y/k.rows, strip.data(), (tmsize_t)(2*strip.size())) >= 0;
            }
        }
        for(int q = 0; ok && q < k.samples && !k.chunky; q++){
            for(uint64_t i = 0; i < slice.size(); i++) slice[i] = valueOf(k, z, (uint64_t)q, i);
            const uint16_t* const from = slice.data();
            if(k.tile){
                tile.resize((size_t)k.tile*k.tile);
                uint32_t at = (uint32_t)q*TIFFNumberOfTiles(t)/(uint32_t)k.samples;
                for(uint32_t y = 0; ok && y < Y; y += k.tile) for(uint32_t x = 0; ok && x < X; x += k.tile){
                    for(uint32_t r = 0; r < k.tile; r++) std::memcpy(&tile[(size_t)r*k.tile], from + (y + r)*X + x, 2*k.tile);
                    if(k.eight) for(size_t i = 0; i < tile.size(); i++) ((unsigned char*)tile.data())[i] = (unsigned char)tile[i];
                    ok = TIFFWriteEncodedTile(t, at++, tile.data(), (tmsize_t)((k.eight ? 1 : 2)*tile.size())) >= 0;
                }
            }
            else{
                uint32_t at = (uint32_t)q*TIFFNumberOfStrips(t)/(uint32_t)k.samples;
                for(uint32_t y = 0; ok && y < Y; y += k.rows){
                    std::vector<uint16_t> strip(from + y*X, from + std::min<uint64_t>(Y, y + k.rows)*X);
                    ok = TIFFWriteEncodedStrip(t, at++, strip.data(), (tmsize_t)(2*strip.size())) >= 0;
                }
            }
        }
        ok = ok && TIFFWriteDirectory(t);
    }
    if(t) TIFFClose(t);
    if(!ok) check(false, "no file "+name);
    return name;
}
// (what the values of such a file are: the samples of a pixel side by side, or in MATLAB's order y, x, sample, slice)
static bool holds(const Ptr at, const Kind &k, const bool flip){
    const uint16_t* const o = (const uint16_t*)(uintptr_t)at;
    const uint64_t n = (uint64_t)k.samples;
    for(uint64_t z = 0; z < k.z; z++) for(uint64_t q = 0; q < n; q++)
        for(uint64_t y = 0; y < Y; y++) for(uint64_t x = 0; x < X; x++){
            const uint64_t i = flip ? y + (x + (q + z*n)*X)*Y : ((z*Y + y)*X + x)*n + q;
            if(k.eight ? ((const unsigned char*)o)[i] != (unsigned char)valueOf(k, z, q, y*X + x) : o[i] != valueOf(k, z, q, y*X + x)) return false;
        }
    return true;
}
static Did reads(S::Lender* l, const char* hooks, const std::vector<std::string> &files, const std::vector<Kind> &kinds, const bool flip, void* stream, const uint64_t freeB, S* given = nullptr){
    Did d;
    fake_free(freeB);
    setenv("CPPTIFF_GPU_TEST_FAIL", (std::string("lendsays:0,countcold:1,waits:0,")+hooks).c_str(), 1);
    said();
    S own, &s = given ? *given : own;
    s.lender = l;
    std::vector<GpuTiffRead> r;
    std::vector<Ptr> at;
    uint64_t off = 0;
    for(size_t i = 0; i < files.size(); i++){
        at.push_back(out + off);
        r.push_back(GpuTiffRead{files[i], {}, (void*)(uintptr_t)(out + off)});
        off += X*Y*2*kinds[i].z*(uint64_t)kinds[i].samples;
    }
    std::memset((void*)(uintptr_t)out, 0, off);
    const auto t = Clock::now();
    const uint8_t bad = gpuReadTiff(r, flip, stream, 2, d.err, l || given ? &s : nullptr);
    d.ms = since(t);
    cuStreamSynchronize(stream);
    d.ok = !bad;
    for(size_t i = 0; i < files.size() && d.ok; i++) d.ok = holds(at[i], kinds[i], flip);
    d.line = said();
    return d;
}
static std::string told(const Lends &l){ return l.did+" ("+std::to_string(l.state)+"/"+std::to_string(l.reason)+")"; }
static int runsOf(const Did &d){ return (int)d.number("runs "); }

static void serve(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    const std::vector<std::pair<const char*, std::vector<Kind>>> all{{"strips of 32 KiB", {{16, 0, 1, false, 0, 64}}}, {"strips of 512 KiB, a predictor", {{256, 0, 1, true, 0, 64}}}, {"tiles", {{0, 128, 1, false, 0, 64}}},
        {"planes", {{64, 0, 3, true, 0, 20}}}, {"raw strips beside zstd", {{32, 0, 1, false, 20, 60}}}, {"two files", {{32, 0, 1, false, 0, 30}, {0, 256, 1, true, 0, 34}}},
        {"short last strips", {{100, 0, 1, false, 0, 64}}}, {"short last strips of one row", {{511, 0, 1, false, 0, 64}}}, {"short last strips that take more", {{260, 0, 1, false, 0, 64, 0, 0, 0, 90}}}};
    int number = 0;
    // (lots: with 65,536 small frames beside a part's zstd strips in place of 256, whose room an offer's whole 2 MiB would hide)
    for(auto &x : all) for(const bool flip : {false, true}) for(const bool lots : {false, true}){
        if(lots && !std::strstr(x.first, "short last")) continue;
        const char* const hooks = lots ? "borrow:1,fillers:65536,nvcount:0" : "borrow:1";
        std::vector<std::string> f;
        for(auto &k : x.second) f.push_back(make(k, number++));
        const std::string name = std::string("serve, ")+x.first+(flip ? ", MATLAB's order" : "")+(lots ? ", 65,536 small frames a part" : "")+": ";
        Did z = reads(nullptr, "", f, x.second, flip, s, shortFree);
        const uint64_t held = fake_used(), pinnedB = fake_pinnedheld();
        Lends none;
        reads(&none, hooks, f, x.second, flip, s, shortFree);
        const int n = (int)none.offers.size();
        bool good = z.ok && n > 1;
        std::string why = z.err+std::to_string(n)+" offers";
        uint64_t before = 0;
        for(int k = 0; k < n; k++){
            Lends l;
            l.gives = l.watches = true;
            l.serve = k;
            const Did d = reads(&l, hooks, f, x.second, flip, s, shortFree);
            const bool parts = l.batches > before && (k || l.batches == l.first);
            const bool fine = d.ok && told(l) == "lend back 3/0 (3/0)" && l.calledOut.empty() && !fake_misplaced() && fake_inblock() > 0 && l.untouched() && parts && runsOf(d) == 1 &&
                              fake_used() == held && fake_pinnedheld() == pinnedB;
            if(!fine) why += "; offer "+std::to_string(k)+": "+d.err+told(l)+", out:"+l.calledOut+", misplaced "+std::to_string(fake_misplaced())+" ("+fake_wrong()+") of "+std::to_string(fake_inblock())+", untouched "+
                             std::to_string(l.untouched())+", parts "+std::to_string(l.batches)+", held "+std::to_string(fake_used())+" for "+std::to_string(held)+", pinned "+std::to_string(fake_pinnedheld())+" for "+std::to_string(pinnedB)+"; "+d.line;
            good = good && fine;
            before = l.batches;
            fake_block(0, 0);
            fake_log(0);
        }
        z = reads(nullptr, "", f, x.second, flip, s, shortFree);
        check(good && z.ok && fake_used() == held, name+why);
        for(auto &q : f) unlink(q.c_str());
    }
}
// A block taken whatever way the read planned for itself (see planOwn): two parts at a time, one at a time in parts cut smaller, or by the CPU. It leaves
// nothing of that plan: the values, what is told of the block, and the profile's words are those of a read in a block
static void taken(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{path};
    warm(s);
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    struct Way { const char *what, *runs, *words; uint64_t freeB; };
    for(const Way &w : {Way{"two parts at a time", "by the GPU/GPU", "memory: two parts at a time", 88*MiB}, Way{"one part at a time", "by the GPU/GPU", "(down to ", 40*MiB}, Way{"by the CPU", "by the CPU/CPU", "strips decoded on the host", 16*MiB}}){
        Lends no;
        const Did z = reads(&no, "borrow:1,shortread:0", f, k, false, s, w.freeB);
        check(z.ok && z.has(w.runs) && z.has(w.words) && no.offers.size() > 1, std::string("taken, ")+w.what+": the read's own way: "+std::to_string(no.offers.size())+" offers; "+z.err+z.line);
        for(const bool last : {false, true}){
            Lends l;
            l.gives = l.watches = true;
            l.serve = last ? (int)no.offers.size() - 1 : 0;
            const Did d = reads(&l, "borrow:1,shortread:0", f, k, false, s, w.freeB);
            check(d.ok && told(l) == "lend back 3/0 (3/0)" && l.calledOut.empty() && !fake_misplaced() && fake_inblock() > 0 && l.untouched() && runsOf(d) == 1 && d.has("borrowed: yes") && !d.has("two parts at a time") && !d.has("(down to ") &&
                  !d.has("strips decoded on the host"), std::string("taken, ")+w.what+(last ? ", last offer: " : ", first offer: ")+told(l)+", out:"+l.calledOut+", misplaced "+std::to_string(fake_misplaced())+" ("+fake_wrong()+"); "+d.err+d.line);
            fake_block(0, 0);
            fake_log(0);
        }
    }
}
static void ends(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    read(nullptr, "", s);
    const uint64_t held = fake_used();
    // (hooks; bad; what lend and back were told; runs; whether the read works; the profile's word)
    struct End { const char* hooks; int bad; const char* told; int runs; bool works; const char* borrowed; };
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    // (the line on memory as the programs that read it know it: one a call, whatever became of the call, whether it borrowed said by yes or no)
    const std::regex agreed("\\bshort: (?:yes|no) \\([^()\\n]*\\)[^\\n]*?, borrowed: (yes|no)\\b[^\\n]*?, thread (\\d+)\\b");
    std::string kinds, unlike;
    const auto lineOf = [&](const std::string &what, const std::string &text, const bool borrowed){
        std::smatch m;
        size_t n = 0;
        for(size_t at = text.find("cpptiff GPU memory: "); at != std::string::npos; at = text.find("cpptiff GPU memory: ", at + 1)) n++;
        if(n != 1 || !std::regex_search(text, m, agreed) || m[1] != (borrowed ? "yes" : "no")) unlike += " | "+what+", "+std::to_string(n)+" lines: "+text;
        kinds += (kinds.empty() ? "" : ", ")+what;
    };
    for(const End &e : std::vector<End>{{"", 0, "lend back 3/0 (3/0)", 1, true, "yes"}, {"lent:0", 0, "lend back 2/0 (2/0)", 2, true, "no"}, {"lent:1", 0, "lend back 2/0 (2/0)", 2, true, "no"},
                                        {"lent:2", 0, "lend back 4/0 (4/0)", 2, true, "yes, again"}, {"part:1", 0, "lend back 4/0 (4/0)", 2, false, "yes, again"}, {"lentless:200000", 0, "lend back 2/3 (2/3)", 1, true, "no"},
                                        {"", 1, "lend back 2/3 (2/3)", 1, true, "no"}, {"", 2, "lend back 2/2 (2/2)", 1, true, "no"}, {"", 3, "lend back 2/3 (2/3)", 1, true, "no"}, {"", 4, "lend back 2/12 (2/12)", 1, true, "no"}, {"", 5, "lend back 2/1 (2/1)", 1, true, "no"}, {"", 6, "lend back 2/2 (2/2)", 1, true, "no"},
                                        {"lent:0", 4, "lend back 2/12 (2/12)", 1, true, "no"}, {"lentless:200000,part:1", 0, "lend back 2/3 (2/3)", 1, false, "no"}}){
        Lends l;
        l.gives = l.watches = true;
        l.serve = 9;
        l.bad = e.bad;
        const std::string hooks = std::string("borrow:1")+(*e.hooks ? "," : "")+e.hooks;
        const Did d = read(&l, hooks.c_str(), s);
        fake_block(0, 0);
        fake_notours(0, 0, 0);
        fake_log(0);
        const uint64_t after = fake_used();
        const bool untouched = l.untouched();
        lineOf(std::string(e.bad ? "refused" : !e.works ? "failed" : !std::strcmp(e.borrowed, "yes") ? "borrowed" : !std::strcmp(e.borrowed, "no") ? "not borrowed" : "run again")+(e.works ? "" : std::string(", ")+e.borrowed), d.line, e.borrowed[0] == 'y');
        const Did z = e.works ? Did() : read(nullptr, hooks.c_str(), s);
        if(!e.works) lineOf("failed, no lender", z.line, false);
        check(d.ok == e.works && told(l) == e.told && runsOf(d) == e.runs && l.calledOut.empty() && untouched && d.has((std::string("borrowed: ")+e.borrowed).c_str()) && (e.works ? after == held : !d.err.empty() && d.err == z.err),
              std::string("ends, ")+(e.bad ? "a block that will not do, " : "")+hooks+": "+told(l)+", "+std::to_string(runsOf(d))+" runs, out:"+l.calledOut+(untouched ? "" : ", block written")+", held "+std::to_string(after)+" for "+std::to_string(held)+"; "+d.err+" | "+z.err);
    }
    lineOf("no lender", read(nullptr, "", s).line, false);
    check(unlike.empty(), "ends, the line on memory, as agreed: "+kinds+unlike);
    // (after a block that will not do the read goes step by step as one that asked nobody, by the GPU in small parts or by the CPU: but for the question's own calls)
    for(const char* const way : {"", ",shortread:1"}){
        Did a, d;
        // (once before, for the pinned buffer that its way makes and keeps)
        logged(nullptr, (std::string("borrow:1")+way).c_str(), a, s);
        const Calls none = logged(nullptr, (std::string("borrow:1")+way).c_str(), a, s);
        for(int bad = 1; bad < 6; bad++){
            Lends l;
            l.gives = true;
            l.serve = 9;
            l.bad = bad < 5 ? bad : 0;
            const Calls c = logged(&l, (std::string("borrow:1")+way+(bad == 5 ? ",lentless:200000" : "")).c_str(), d, s);
            const std::string more = differ(c, none);
            check(d.ok && l.state == S::Unused && more == (bad < 5 ? "1 cuEventCreate" : "1 cuEventCreate, 1 cuEventRecord"), "ends, as with 0 after a block that will not do, "+std::to_string(bad)+way+": "+more);
        }
    }
    // (a capture of the caller's stream that the program begins as it is asked, or as the block goes back after a failure)
    for(int mode = 0; mode < 3; mode++) for(const bool later : {false, true}){
        Lends l;
        l.gives = l.watches = true;
        const auto begin = [&]{ cuStreamBeginCapture_v2(s, mode); };
        if(later) l.inBack = begin; else l.inside = begin;
        fake_free(shortFree);
        std::memset((void*)(uintptr_t)out, 0, Z*MiB);
        setenv("CPPTIFF_GPU_TEST_FAIL", later ? "countcold:1,borrow:1,lent:2" : "countcold:1,borrow:1", 1);
        S g; g.lender = &l;
        std::string err;
        const bool bad = gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, false, s, 2, err, &g);
        void* graph = nullptr;
        const bool whole = !cuStreamEndCapture(s, &graph) && graph;
        fake_block(0, 0);
        fake_log(0);
        check(!bad && right(out) && whole && told(l) == (later ? "lend back 4/0 (4/0)" : "lend back 2/5 (2/5)"), std::string("ends, a capture begun ")+(later ? "as a failed read gives back" : "as it is asked")+", mode "+std::to_string(mode)+": "+told(l)+(whole ? "" : ", spoiled")+err);
    }
    // (a file that is not there: the error of 0, nobody asked)
    {
        Lends l;
        l.gives = true;
        const Did d = read(&l, "borrow:1", s, shortFree, 2, (path+".none").c_str()), z = read(nullptr, "borrow:1", s, shortFree, 2, (path+".none").c_str());
        check(!d.ok && !l.asked && d.err == z.err && runsOf(d) == 1, "ends, a missing file: "+d.err);
    }
    // (one cut short before the call, and one behind the question: its strips are not all there then, and the CPU, which reads the file again once the block is back, says so)
    for(const bool behind : {false, true}){
        const Kind k{32, 0, 1, false, 0, 64};
        const std::string f = make(k, 90), g = make(k, 91);
        struct stat st;
        stat(f.c_str(), &st);
        const auto cut = [&](const std::string &n){ if(truncate(n.c_str(), st.st_size/3)) check(false, "ends: not cut"); };
        Lends l;
        l.gives = l.watches = true;
        if(behind) l.inside = [&]{ cut(f); }; else cut(f);
        cut(g);
        Did d = reads(&l, "borrow:1", {f}, {k}, false, s, shortFree);
        fake_log(0);
        Did z;
        if(!behind) z = reads(nullptr, "borrow:1", {f}, {k}, false, s, shortFree);
        fake_block(0, 0);
        const size_t at = d.err.find(f);
        check(!d.ok && !d.err.empty() && at != std::string::npos && (behind ? told(l) == "lend back 3/0 (3/0)" && runsOf(d) == 1 && l.untouched() && l.calledOut.empty() : !l.asked && runsOf(d) == 1 && d.err == z.err),
              std::string("ends, a file cut short ")+(behind ? "behind the question" : "before")+": "+told(l)+", "+std::to_string(runsOf(d))+" runs; "+d.err+" | "+z.err);
        unlink(f.c_str()); unlink(g.c_str());
    }
}
// (hooks that leave a context or a slot as after lost work: a process each)
static void last(const char* name, const std::string &hooks, const char* want, const int runs, const bool throws, const std::string &error = std::string()){
    warm();
    Lends l;
    l.gives = l.watches = true;
    Did d;
    bool threw = false;
    try{ d = read(&l, ("borrow:1,"+hooks).c_str()); }
    catch(const std::exception&){ threw = true; d.line = said(); }
    fake_log(0);
    check(threw == throws && !d.ok && told(l) == want && l.calledOut.empty() && (throws || runsOf(d) == runs) && (l.state == S::MayRun || l.untouched()) && d.err.find(error) != std::string::npos, std::string(name)+": "+told(l)+", "+std::to_string(runsOf(d))+" runs"+(threw ? ", thrown" : "")+", out:"+l.calledOut+"; "+d.err);
}
static void lost(){
    // (work that may still run, though none of it was in the block: the error says that nothing was queued, and why the read failed)
    last("lost", "lent:0,part:0,slotlost:0", "lend back 2/0 (2/0)", 1, false, "it had queued no GPU work, so nothing of it writes into out");
    // (the slot is free again once its work is seen done: the next read works)
    const Did d = read(nullptr, "");
    check(d.ok, "lost: a read after it: "+d.err);
}
static void lostused(){ last("lostused", "lent:2,slotlost:0", "lend back 5/0 (5/0)", 1, false); }
static void escaped(){ last("escaped", "escape:0", "lend back 5/0 (5/0)", 1, true); }
static void escapedearly(){ last("escapedearly", "lent:0,escape:0", "lend back 2/0 (2/0)", 1, true); }
static void hung(){
    setenv("CPPTIFF_GPU_TIMEOUT", "0.3", 1);
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    Lends l;
    l.gives = l.watches = true;
    l.inside = []{ fake_hang(1); };
    l.inBack = []{ fake_hang(0); };
    const Did d = read(&l, "borrow:1", s);
    fake_log(0);
    check(!d.ok && told(l) == "lend back 5/0 (5/0)" && runsOf(d) == 1 && l.calledOut.empty(), "hung: "+told(l)+", out:"+l.calledOut+"; "+d.err);
}
// (one stop, in a process of its own, since a program whose work was set aside is not asked about a block again: INUSE_STOP holds which way, how it stops, whether its work
// goes on, and after how many copies. Its line: the copies seen, whether it stopped, what the stand-in says of the block as it goes back and what its lender is told then, by
// blocks, how the read ended)
struct InUse { const char* name; Kind kind; bool parts; uint64_t freeB; long least, most; };
static const InUse inuseWays[] = {{"in pieces", {16, 0, 1, false, 0, 64, 1}, false, 60*MiB, 3, 1000}, {"whole", {16, 0, 1, false, 0, 16}, false, 20*MiB, 1, 1},
    {"from the second part on", {16, 0, 1, false, 0, 64, 1}, true, 20*MiB, 2, 1000}};
static void inuseStop(const char* what){
    F(void, fake_stop, long, int, int);
    F(int, fake_stopped, long*);
    F(int, fake_blockinuse, void);
    int way = 0, how = 0, hung = 0;
    long n = 0, seen = 0;
    if(std::sscanf(what, "%d %d %d %ld", &way, &how, &hung, &n) != 4) return;
    const InUse &w = inuseWays[way];
    setenv("CPPTIFF_GPU_TIMEOUT", "0.3", 1);
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    const std::vector<Kind> k{w.kind};
    const std::vector<std::string> f{make(w.kind, 0)};
    Lends l;
    l.gives = l.watches = true;
    l.unread = w.parts;
    l.fits = 1;
    (w.parts ? l.twice : l.inside) = [&]{ if(!w.parts || l.parts.size() == 2) fake_stop(n, how, hung); };
    std::string busy;
    l.inBack = [&]{ busy += fake_blockinuse() ? "1" : "0"; fake_hang(0); };
    const Did d = reads(&l, w.parts ? "borrow:1,partmost:16" : "borrow:1", f, k, false, s, w.freeB);
    fake_log(0);
    const int stopped = fake_stopped(&seen);
    std::string told_;
    for(size_t at = 0; (at = l.did.find("back ", at)) != std::string::npos; at += 5) told_ += l.did[at + 5];
    std::printf("STOP %ld %d %s %s %s\n", seen, stopped, busy.empty() ? "-" : busy.c_str(), told_.empty() ? "-" : told_.c_str(), d.ok ? "right" : "failed");
    if(!d.ok || busy.empty()) std::printf("%s | %s\n", d.err.c_str(), d.line.c_str());
    for(auto &x : f) unlink(x.c_str());
}
static void inuse(){
    if(const char* const what = std::getenv("INUSE_STOP")){ inuseStop(what); std::fflush(stdout); unlink(errPath.c_str()); _exit(0); }
    char self[4096] = "";
    if(readlink("/proc/self/exe", self, sizeof self - 1) < 0) return;
    for(size_t way = 0; way < sizeof inuseWays/sizeof inuseWays[0]; way++) for(const int hung : {0, 1}) for(const int how : {0, 1, 2}){
        if(!hung && how == 2) continue;      // (nothing would stop it)
        const InUse &w = inuseWays[way];
        long stops = 0, used = 0, most = 0;
        std::string wrong, all;
        for(long n = how == 0 ? 0 : 1; n < 100; n++){
            const std::string run = "INUSE_STOP='" + std::to_string(way) + " " + std::to_string(how) + " " + std::to_string(hung) + " " + std::to_string(n) + "' '" + self + "' '" + folder + "' in inuse";
            std::string text;
            if(FILE* const q = popen(run.c_str(), "r")){ char b[4096]; size_t got; while((got = std::fread(b, 1, sizeof b, q))) text.append(b, got); pclose(q); }
            long seen = 0;
            int stopped = 0;
            char busy[100] = "", told_[100] = "", end[10] = "";
            const size_t at = text.find("STOP ");
            const bool read = at != std::string::npos && std::sscanf(text.c_str() + at, "STOP %ld %d %99s %99s %9s", &seen, &stopped, busy, told_, end) == 5;
            // (each block's lender is told that work may still run in it exactly when the stand-in's queue has some. And the stand-in's own word is as the stop was made: a
            // copy or more in the block, and their work going on)
            const size_t blocks = std::strlen(busy);
            bool same = read && blocks && blocks == std::strlen(told_) && busy[0] != '-';
            for(size_t i = 0; same && i < blocks; i++) same = (told_[i] - '0' == (int)S::MayRun) == (busy[i] == '1');
            const bool now = same && busy[blocks - 1] == '1';
            if(!same || now != (stopped && hung && n > 0) || std::strcmp(end, now ? "failed" : "right")) wrong += " after " + std::to_string(n) + ": " + text.substr(0, 600);
            most = std::max(most, seen);
            if(!stopped) break;
            stops++;
            used += now;
            all += std::string(" ") + told_;
        }
        check(wrong.empty() && most >= w.least && most <= w.most && stops == most + (how == 0) && used == (hung ? most : 0), std::string("inuse, the upload ") + w.name + ", " + (how == 0 ? "the call after a copy fails" : how == 1 ? "a copy's own call fails" : "no call fails") +
              (hung ? ", its work goes on: " : ", its work ended: ") + std::to_string(most) + " copies, " + std::to_string(stops) + " stops, " + std::to_string(used) + " with the block in use, told" + all + (wrong.empty() ? "" : ". WRONG" + wrong.substr(0, 1500)));
    }
}
static void unwound(){
    warm();
    Lends l;
    l.gives = l.watches = true;
    fake_free(shortFree);
    setenv("CPPTIFF_GPU_TEST_FAIL", "countcold:1,borrow:1", 1);
    l.inside = []{ fake_exit(2); };
    S g; g.lender = &l;
    std::string err;
    bool returned = false;
    std::thread([&]{
        cuCtxSetCurrent(ctx);
        gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, false, nullptr, 2, err, &g);
        returned = true;
    }).join();
    fake_exit(0);
    fake_log(0);
    check(!returned && told(l) == "lend back 5/0 (5/0)" && l.calledOut.empty(), "unwound: a thread ended with the block out: "+told(l)+", out:"+l.calledOut+(returned ? ", it returned" : ""));
}
static void grow(){
    F(void, fake_names, double);
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    struct Case { const char* hooks; double names; int serve; const char* told; };
    for(const Case &c : std::vector<Case>{{"", 0.9, 0, "lend back 3/0 (3/0)"}, {"", 0.9, 2, "lend back 3/0 (3/0)"}, {"", 0.9, 9, "lend back 3/0 (3/0)"}, {"countestimate:20", 3.05, 9, "lend back 3/0 (3/0)"},
                                          {"temproom:0", 3.05, 2, "lend back 3/0 (3/0)"}, {"temproom:0", 3.05, 0, "lend back 3/0 (3/0)"}}){
        fake_names(c.names);
        Lends l;
        l.gives = l.watches = true;
        l.serve = c.serve;
        const Did d = read(&l, (std::string("borrow:1")+(*c.hooks ? "," : "")+c.hooks).c_str(), s);
        fake_log(0);
        check(d.ok && told(l) == c.told && l.calledOut.empty() && !fake_misplaced() && l.untouched(), "grow, "+std::string(c.hooks)+", named "+std::to_string(c.names)+", offer "+std::to_string(c.serve)+": "+told(l)+", out:"+l.calledOut+", misplaced "+
              std::to_string(fake_misplaced())+" "+fake_wrong()+"; "+d.err+d.line);
        fake_block(0, 0);
    }
    fake_names(3.05);
    // (files whose last slices take more than their first strips let on, with little named: a strip that fits by itself once its part's memory grew, one
    // that does so nowhere, several calls of nvCOMP in a part planned by the size named, and that memory grown. lentgrow:0: the block has no room for a part to grow)
    struct Late { uint64_t dense, noise; double names; int serve; const char* hooks; const char* told; const char* says; };
    for(const Late &c : std::vector<Late>{{60, 0, 0.01, 9, "", "lend back 3/0 (3/0)", "up to 954368 given a call"}, {60, 0, 0.05, 2, ",lentgrow:0", "lend back 4/0 (4/0)", "borrowed: yes, again"}, {0, 61, 0.1, 2, ",lentgrow:0", "lend back 3/0 (3/0)", "up to 2 calls a part"},
                                          {0, 61, 0.1, 2, ",lentgrow:0,stripfits:0", "lend back 4/0 (4/0)", "borrowed: yes, again"},
                                          // (the same with the block's room, where the part at its end grows at its start: in one run)
                                          {60, 0, 0.05, 2, "", "lend back 3/0 (3/0)", "borrowed: yes"}, {0, 61, 0.1, 2, "", "lend back 3/0 (3/0)", "borrowed: yes"},
                                          {0, 61, 0.01, 0, "", "lend back 3/0 (3/0)", "up to 1219839 given"},
                                          // (a build whose need is not counted, asked by CPPTIFF_GPU_LEND=1's lender)
                                          {0, 61, 0.1, 9, ",nvcount:0", "lend back 3/0 (3/0)", "borrowed: yes"}}){
        const Kind k{512, 0, 1, false, 0, 64, c.dense, c.noise};
        const std::string f = make(k, 0);
        fake_names(c.names);
        Lends l;
        l.gives = l.watches = true;
        l.serve = c.serve;
        if(std::strstr(c.hooks, "nvcount")) l.when = S::AskAlways;
        const Did d = reads(&l, (std::string("borrow:1,sayslend:1")+c.hooks).c_str(), {f}, {k}, false, s, shortFree);
        fake_log(0);
        check(d.ok && told(l) == c.told && d.has(c.says) && l.calledOut.empty() && !fake_misplaced() && l.untouched(), "grow, strips that take more"+std::string(c.hooks)+", named "+std::to_string(c.names)+": "+told(l)+", misplaced "+
              std::to_string(fake_misplaced())+" "+fake_wrong()+"; "+d.err+d.line);
        fake_block(0, 0);
        unlink(f.c_str());
    }
    fake_names(3.05);
    for(const long at : {0L, 2L}){
        Lends l;
        l.gives = l.watches = true;
        l.inside = [=]{ fake_launchrefuse(at, 1); };
        const Did d = read(&l, "borrow:1", s);
        fake_launchrefuse(0, 0);
        fake_log(0);
        fake_block(0, 0);
        check(d.ok && told(l) == "lend back 4/0 (4/0)" && runsOf(d) == 2 && l.calledOut.empty() && l.untouched(), "grow, no memory for the kernels at launch "+std::to_string(at)+": "+told(l)+", out:"+l.calledOut+"; "+d.err);
    }
}
// A lender that says Unread while strips are left to read: the read's bytes come first, then the second question, with the one offer. The files hold nothing
// but 0xFF while the block is out, so that a strip read then is no strip
struct Hidden {
    std::vector<std::string> names, held;
    explicit Hidden(const std::vector<std::string> &f) : names(f) { for(auto &n : f){ std::ifstream i(n, std::ios::binary); held.emplace_back(std::istreambuf_iterator<char>(i), std::istreambuf_iterator<char>()); } }
    void put(const bool real) const { for(size_t i = 0; i < names.size(); i++){ std::fstream o(names[i], std::ios::binary | std::ios::in | std::ios::out); const std::string none(held[i].size(), (char)0xFF); o.write((real ? held[i] : none).data(), (std::streamsize)held[i].size()); } }
};
static std::string each(const size_t n, const char* const end = " (3/0)"){ std::string t = "lend"; for(size_t i = 0; i < n; i++) t += " lend back 3/0"; return t+end; }
static void unread(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    int number = 0;
    // (with so little free that every kind here goes by the CPU: then the pinned buffer holds all the strips. One that goes in small parts on the GPU has a smaller one)
    const uint64_t byCpu = 20*MiB;
    const std::vector<std::pair<const char*, std::vector<Kind>>> all{{"strips of 32 KiB", {{16, 0, 1, false, 0, 64}}}, {"strips of 512 KiB, a predictor", {{256, 0, 1, true, 0, 64}}}, {"tiles", {{0, 128, 1, false, 0, 64}}},
        {"planes", {{64, 0, 3, true, 0, 20}}}, {"raw strips beside zstd", {{32, 0, 1, false, 20, 60}}}, {"two files", {{32, 0, 1, false, 0, 30}, {0, 256, 1, true, 0, 34}}}, {"zstd's level 19", {{32, 0, 1, false, 0, 64, 32, 0, 19}}}, {"short last strips of one row", {{511, 0, 1, false, 0, 64}}}, {"short last strips of one row, a predictor", {{511, 0, 1, true, 0, 64}}}};
    for(auto &x : all) for(const bool flip : {false, true}){
        std::vector<std::string> f;
        for(auto &k : x.second) f.push_back(make(k, number++));
        const Did z = reads(nullptr, "", f, x.second, flip, s, byCpu);
        const uint64_t held = fake_used(), pinnedB = fake_pinnedheld();
        const Hidden h(f);
        Lends l;
        l.gives = l.watches = l.unread = true;
        l.twice = [&]{ h.put(false); };
        l.inBack = [&]{ h.put(true); };
        const Did d = reads(&l, "borrow:1", f, x.second, flip, s, byCpu);
        fake_log(0);
        check(z.ok && d.ok && told(l) == "lend lend back 3/0 (3/0)" && l.count.size() == 2 && l.count[0] > 1 && l.count[1] == 1 && l.rest[0] == 1 && l.rest[1] == 0 && l.batches == 1 && l.calledOut.empty() && !fake_misplaced() && fake_inblock() > 0 && l.untouched() && runsOf(d) == 1 &&
              fake_used() == held && fake_pinnedheld() == pinnedB, std::string("unread, ")+x.first+(flip ? ", MATLAB's order: " : ": ")+told(l)+", offers "+std::to_string(l.count.empty() ? 0 : l.count[0])+" and "+std::to_string(l.count.size() < 2 ? 0 : l.count[1])+
              ", parts "+std::to_string(l.batches)+", out:"+l.calledOut+", misplaced "+std::to_string(fake_misplaced())+" ("+fake_wrong()+"), held "+std::to_string(fake_used())+" for "+std::to_string(held)+", pinned "+std::to_string(fake_pinnedheld())+" for "+std::to_string(pinnedB)+"; "+d.err+d.line);
        fake_block(0, 0);
        for(auto &q : f) unlink(q.c_str());
    }
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{make(k[0], number++)};
    Did z = reads(nullptr, "", f, k, false, s, shortFree);
    const uint64_t held = fake_used(), pinnedB = fake_pinnedheld();
    // (strips read before the second question are looked at as fully as in the block: with one of them refused, by its trees or by its sequences, there is no second
    // question, nothing is lent, and the values are right by the read's own way)
    for(const char* const hook : {"", ",trees:0", ",follow:0"}) for(const uint64_t freeB : {byCpu, shortFree}) for(const bool flip : {false, true}){
        const std::string h = hook;
        Lends l;
        l.gives = l.watches = l.unread = true;
        const Did d = reads(&l, ("borrow:1"+h).c_str(), f, k, flip, s, freeB);
        fake_log(0);
        const std::string want = h.empty() ? "lend lend back 3/0" : "lend";
        check(d.ok && l.did == want && (h.empty() ? fake_inblock() > 0 : !fake_inblock() && !l.given), "unread, strips read first"+(h.empty() ? "" : ", one refused"+h)+", "+std::to_string(freeB/MiB)+" MiB free"+(flip ? ", MATLAB's order: " : ": ")+told(l)+
              ", in the block "+std::to_string(fake_inblock())+"; "+d.err+d.line);
        fake_block(0, 0);
    }
    // (no reading: no piece told, one a byte too small for the first offer, one for a smaller offer, one for a first offer of two parts. The next read asks at once)
    for(int what = 0; what < 4; what++){
        for(int again = 0; again < 2; again++){
            Lends l;
            l.gives = l.unread = true;
            l.fits = what == 0 ? -1 : what == 2 ? 1 : 0;
            l.less = what == 1;
            const Did d = reads(&l, what == 3 ? "borrow:2,sayslend:1,onepart:0" : "borrow:2,sayslend:1", f, k, false, s, shortFree);
            check(d.ok && told(l) == "lend (1/10)" && d.has(what ? "a piece fits, read first: not cut for it, its own way is by the GPU" : "nothing lent"), std::string("unread, ")+(what == 3 ? "no offer of one part" : what == 0 ? "no piece told" : what == 1 ? "a piece too small" : "a smaller offer's piece")+": "+told(l)+"; "+d.err+d.line);
        }
    }
    // (a no to the second question)
    {
        z = reads(nullptr, "", f, k, false, s, shortFree);
        int fine = 0;
        std::string why;
        for(int i = 0; i < 200; i++){
            Lends l;
            l.unread = true;
            const Did d = reads(&l, "borrow:1", f, k, false, s, shortFree);
            const bool one = d.ok && told(l) == "lend lend (1/0)" && fake_used() == held && fake_pinnedheld() == pinnedB;
            fine += one;
            if(!one && why.empty()) why = told(l)+", held "+std::to_string(fake_used())+" for "+std::to_string(held)+", pinned "+std::to_string(fake_pinnedheld())+" for "+std::to_string(pinnedB)+"; "+d.err+d.line;
        }
        check(fine == 200, "unread, a no to the second question: "+std::to_string(fine)+" of 200 reads as with 0; "+why);
    }
    // (and where the read's own way is parts on the GPU: its plan is as it was)
    {
        Lends l;
        l.unread = true;
        const Did d = reads(&l, "borrow:1,shortread:0", f, k, false, s, 88*MiB);
        check(d.ok && told(l) == "lend lend (1/0)" && d.has("by the GPU/GPU"), "unread, a no, parts on the GPU: "+told(l)+"; "+d.err+d.line);
    }
    // (a block too small, and one whose room gives the part other places)
    for(const bool page : {true, false}){
        const Hidden h(f);
        Lends l;
        l.gives = l.unread = true;
        l.bad = page;
        l.twice = [&]{ h.put(false); };
        l.inBack = [&]{ h.put(true); };
        const Did d = reads(&l, page ? "borrow:1" : "borrow:1,lentless:20480", f, k, false, s, shortFree);
        check(d.ok && told(l) == "lend lend back 2/3 (2/3)" && l.untouched() && runsOf(d) == 1, std::string("unread, a block ")+(page ? "a page" : "20 MiB")+" too small: "+told(l)+"; "+d.err+d.line);
    }
    // (work put on the caller's stream as the lender was asked again: at most 1 ms of waiting with the block out)
    {
        Lends l;
        l.gives = l.unread = true;
        l.twice = [&]{ fake_kernel(s, 60, 0, 0, 0); };
        double out_ = 0;
        const auto t = Clock::now();
        l.inBack = [&]{ out_ = since(t); };
        const Did d = reads(&l, "borrow:1", f, k, false, s, shortFree);
        check(d.ok && told(l) == "lend lend back 2/11 (2/11)" && out_ < 60, "unread, the stream busy again: "+told(l)+", back after "+std::to_string((int)out_)+" ms; "+d.err+d.line);
    }
    // (the program's work before the read: waited for as long as told, and no longer than the block wins)
    {
        { Lends g; g.gives = true; check(read(&g, "borrow:1", s).ok && g.state == S::Used, "unread, a read that borrows ends the pause after so many a no"); }
        Did d;
        for(int i = 0; i < 4; i++){ kernelNext(s, 25); d = read(nullptr, "borrow:2,sayslend:1", s); Lends l; kernelNext(s, 25); d = read(&l, "borrow:2,sayslend:0", s); }
        for(const double ms : {25., 1500.}){
            Lends l;
            l.gives = l.unread = true;
            usleep(200000);
            kernelNext(s, ms);
            d = read(&l, "borrow:2,sayslend:1", s);
            check(d.ok && (ms < 100 ? told(l) == "lend lend back 3/0 (3/0)" : told(l) == "lend (1/10)" && d.has("the program's work goes on")), "unread, work of "+std::to_string((int)ms)+" ms before the read: "+told(l)+"; "+d.err+d.line);
        }
    }
    const std::string whole = Hidden(f).held[0];
    // (a strip that is damaged: as with 0, asked once)
    {
        TIFF* const t = TIFFOpen(f[0].c_str(), "r");
        TIFFSetDirectory(t, 40);
        const uint64_t at = TIFFGetStrileOffset(t, 5);
        TIFFClose(t);
        { std::fstream o(f[0], std::ios::binary | std::ios::in | std::ios::out); o.seekp((std::streamoff)at); o.write("\0\0\0\0", 4); }
        const Did as0 = reads(nullptr, "", f, k, false, s, shortFree);
        Lends l;
        l.gives = l.unread = true;
        const Did d = reads(&l, "borrow:1", f, k, false, s, shortFree);
        check(!as0.ok && !d.ok && !as0.err.empty() && d.err == as0.err && told(l) == "lend (1/10)" && d.has("cannot be read first"), "unread, a damaged strip: "+told(l)+"; "+d.err+" ; as with 0: "+as0.err+" ; "+d.line);
    }
    // (small parts on the GPU, and a pinned buffer for one of them only: nothing read ahead, and no pause: the next read asks too)
    {
        { std::fstream o(f[0], std::ios::binary | std::ios::in | std::ios::out); o.write(whole.data(), (std::streamsize)whole.size()); }
        { Lends g; g.gives = true; check(read(&g, "borrow:1", s).ok && g.state == S::Used, "unread, a read that borrows ends the pause after so many a no"); }
        gpuReleaseTiffBuffers();
        for(int again = 0; again < 2; again++){
            Lends l;
            l.gives = l.unread = true;
            const Did d = reads(&l, "borrow:2,sayslend:1", f, k, false, s, shortFree);
            check(d.ok && told(l) == "lend (1/10)" && d.has("does not hold its strips") && d.has("by the GPU/GPU"), "unread, small parts on the GPU: "+told(l)+"; "+d.err+d.line);
        }
    }
    unlink(f[0].c_str());
}
// A lender whose largest idle piece has so many bytes: beside waiting threads, where it lends only for bytes that are read, a read borrows with each piece
// with which it does alone, for the same number of parts but that none is of more than 64 MiB
// A read whose parts ask by themselves and that borrows for the first: the rest asks by its times alone; and one whose lender has nothing for the rest is told as a loan of no known time
static void half(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{make(k[0], 995)};
    const char* const hooks = "borrow:2,partmost:16,fixzero:900,fixlent:300";
    int lent = 0, parted = 0, wrong = 0;
    double lost = 0, reads_ = 0;
    std::string why;
    const auto one = [&](const size_t stopAt, Lends &l){
        l.gives = l.unread = true;
        l.fits = 1;
        l.spread = 4*MiB;
        l.stopAt = stopAt;
        return reads(&l, hooks, f, k, false, s, 20*MiB);
    };
    for(int i = 0; i < 40; i++){
        Lends l;
        const Did d = one(~(size_t)0, l);
        wrong += !d.ok;
        lent += l.parts.size() > 1 && d.has("lending: lent |");
        if(d.has("lending: lent for ") && ++parted < 3) why += d.line;
        lost = d.number("lost ");
        reads_ = d.number("reads ");
    }
    check(!wrong && lent >= 20 && !parted, "half: of 40 reads "+std::to_string(lent)+" borrowed for each part, "+std::to_string(parted)+" for some only, "+std::to_string(wrong)+" wrong; "+why);
    // (the first after a loan may be due to compare: then no part asks for a block, but it may ask one question first, whose cost its account books. So the account is noted
    // again after each such read)
    Lends l;
    Did d;
    for(int i = 0; i < 3 && l.parts.empty(); i++){
        if(i){
            lost = d.number("lost ");
            reads_ = d.number("reads ");
        }
        d = one(1, l);
    }
    check(d.ok && l.parts.size() == 2 && d.has("lending: lent for 1 of ") && d.has(" parts, then (nothing lent; the rest ") && d.has("| taught |") && std::fabs(d.number("lost ") - lost) < 0.002 && d.number("reads ") > reads_,
          "half: one lent to for its first part: lost "+std::to_string(d.number("lost "))+" for "+std::to_string(lost)+"; "+told(l)+d.err+d.line);
    for(auto &x : f) unlink(x.c_str());
}
static void piece(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    const Ptr was = out;
    fake_free(4096*MiB);
    if(cuMemAlloc_v2(&out, 256*MiB)){ check(false, "piece: no output"); out = was; return; }
    struct Piece : Lends {
        uint64_t has = 0;
        bool beside = false;
        int refused = 0;
        Piece(){
            arg = static_cast<Lends*>(this);
            lend = [](void* me, const S::Need* n, S::Piece* p) -> uint64_t {
                Piece &l = *static_cast<Piece*>((Lends*)me);
                l.asked++;
                l.offers.assign(n->offers, n->offers + n->count);
                uint64_t k = 0;
                while(k < n->count && n->offers[k].bytes > l.has) k++;
                if(k == n->count){ l.refused++; return 0; }
                if(l.beside && n->restReads){ p[0].bytes = l.has; l.reason = S::Unread; return 0; }
                l.parts.push_back(n->part);
                l.given = n->offers[k].bytes;
                p[0].base = (void*)(uintptr_t)block;
                p[0].bytes = l.given;
                return k + 1;
            };
        }
    };
    for(const uint64_t z : {(uint64_t)16, (uint64_t)32, (uint64_t)64, (uint64_t)128, (uint64_t)256}){
        const std::vector<Kind> k{{16, 0, 1, false, 0, z}};
        const std::vector<std::string> f{make(k[0], 900 + (int)z)};
        const Did zero = reads(nullptr, "", f, k, false, s, 20*MiB);
        Piece all;
        all.has = blockBytes;
        const Did whole = reads(&all, "borrow:1", f, k, false, s, 20*MiB);
        const std::vector<S::Offer> offers = all.offers;
        check(zero.ok && whole.ok && all.state == (uint64_t)S::Used && offers.size() >= (z >= 32 ? 2 : 1), "piece, "+std::to_string(z)+" MiB with all it needs: "+std::to_string(offers.size())+" offers; "+whole.err+whole.line);
        int cells = 0, differ = 0, wrong = 0, big = 0;
        std::string why;
        for(size_t j = 0; j <= offers.size(); j++){
            // (each offer's own bytes, and a page less than the last one's: nobody lends)
            const uint64_t has = j < offers.size() ? offers[j].bytes : offers.back().bytes - 4096;
            Piece alone, beside;
            alone.has = beside.has = has;
            beside.beside = true;
            const Did a = reads(&alone, "borrow:1", f, k, false, s, 20*MiB), b = reads(&beside, "borrow:1,partsays:0", f, k, false, s, 20*MiB);
            const bool lent = alone.state == (uint64_t)S::Used, also = beside.state == (uint64_t)S::Used && (beside.parts.size() == 1 || !beside.refused);
            cells++;
            wrong += !a.ok || !b.ok;
            // (the parts' strips of 32 KiB; a piece that holds the whole read may have it in one)
            size_t at = 0;
            int parts = 0;
            while((at = b.line.find("cpp-tiff lending part ", at)) != std::string::npos){
                size_t part = 0, first = 0, last = 0;
                if(std::sscanf(b.line.c_str() + at, "cpp-tiff lending part %zu: strips %zu to %zu", &part, &first, &last) != 3 || ((last - first)*32*1024 > 64*MiB && beside.parts.size() > 1)) big++;
                parts++;
                at++;
            }
            if(lent != also || (lent && parts != (int)beside.parts.size()) || (j == offers.size() && lent)){
                differ++;
                if(why.size() < 1500) why += "; a piece of "+std::to_string(has >> 20)+" MiB: alone "+(lent ? "lent" : "not")+", beside "+(also ? "lent" : "not")+" in "+std::to_string(parts)+" parts: "+b.line.substr(0, 500);
            }
        }
        check(cells >= (int)offers.size() + 1 && !differ && !wrong && !big, "piece, "+std::to_string(z)+" MiB: "+std::to_string(cells)+" pieces, "+std::to_string(differ)+" lent otherwise beside threads than alone, "+std::to_string(wrong)+" reads wrong, "+std::to_string(big)+" parts of more than 64 MiB"+why);
        for(auto &q : f) unlink(q.c_str());
    }
    cuMemFree_v2(out);
    out = was;
}
// A lender that says Unread, and a read that is asked for part by part: its bytes in pieces of 16 MiB here, where the piece holds no more than one offer of
// two parts or the pinned buffer not all of them
static void apart(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    int number = 0;
    const char* const on = "borrow:1,partmost:16";
    const uint64_t byCpu = 20*MiB;
    // (the last two: small strips first and large ones last, and the other way round, so that no part is a share of the read)
    const std::vector<std::pair<const char*, std::vector<Kind>>> all{{"strips of 32 KiB", {{16, 0, 1, false, 0, 64}}}, {"strips of 512 KiB, a predictor", {{256, 0, 1, true, 0, 64}}}, {"tiles", {{0, 128, 1, false, 0, 64}}},
        {"raw strips beside zstd", {{32, 0, 1, false, 20, 60}}}, {"small strips, then large", {{16, 0, 1, false, 0, 30}, {0, 256, 1, true, 0, 34}}}, {"large strips, then small", {{512, 0, 1, false, 0, 34}, {16, 0, 1, false, 0, 30}}}};
    for(auto &x : all) for(const bool flip : {false, true}){
        std::vector<std::string> f;
        for(auto &k : x.second) f.push_back(make(k, number++));
        const Did z = reads(nullptr, "", f, x.second, flip, s, byCpu);
        const uint64_t held = fake_used(), pinnedB = fake_pinnedheld();
        const Hidden h(f);
        Lends l;
        l.gives = l.watches = l.unread = true;
        l.fits = 1;
        l.spread = 4*MiB;
        l.twice = [&]{ h.put(false); };
        l.inBack = [&]{ h.put(true); };
        const Did d = reads(&l, "borrow:1,partmost:16,partsays:0", f, x.second, flip, s, byCpu);
        fake_log(0);
        const size_t n = l.parts.size();
        bool order = n > 2;
        for(size_t i = 0; i < n; i++) order = order && l.parts[i] == i && l.rest[i + 1] == 0 && l.count[i + 1] == 1;
        check(z.ok && d.ok && told(l) == each(n) && order && l.batches == n && l.calledOut.empty() && !fake_misplaced() && fake_inblock() > 0 && l.untouched() && runsOf(d) == 1 && fake_used() == held && fake_pinnedheld() == pinnedB,
              std::string("apart, ")+x.first+(flip ? ", MATLAB's order: " : ": ")+told(l)+", parts "+std::to_string(n)+" and "+std::to_string(l.batches)+", out:"+l.calledOut+", misplaced "+std::to_string(fake_misplaced())+" ("+fake_wrong()+"), held "+std::to_string(fake_used())+
              " for "+std::to_string(held)+", pinned "+std::to_string(fake_pinnedheld())+" for "+std::to_string(pinnedB)+"; "+d.err+d.line);
        fake_block(0, 0);
        // (what the forecast is told at each part: all the strips from there on, by the files' own numbers)
        std::vector<double> stored, decoded, frames;
        for(size_t i = 0; i < f.size(); i++){
            TIFF* const t = TIFFOpen(f[i].c_str(), "r");
            do{
                uint16_t comp = 1;
                TIFFGetField(t, TIFFTAG_COMPRESSION, &comp);
                const uint32_t m = TIFFIsTiled(t) ? TIFFNumberOfTiles(t) : TIFFNumberOfStrips(t);
                for(uint32_t j = 0; j < m; j++){
                    stored.push_back((double)TIFFGetStrileByteCount(t, j));
                    decoded.push_back((double)(TIFFIsTiled(t) ? TIFFTileSize(t) : TIFFVStripSize(t, [&]{ uint32_t rows = 0, high = 0; TIFFGetFieldDefaulted(t, TIFFTAG_ROWSPERSTRIP, &rows); TIFFGetField(t, TIFFTAG_IMAGELENGTH, &high); return std::min(rows, high - std::min(high, j*rows)); }())));
                    frames.push_back(comp == COMPRESSION_ZSTD);
                }
            } while(TIFFReadDirectory(t));
            TIFFClose(t);
        }
        size_t at = 0, next = 0, lines = 0;
        bool same = true;
        std::string why;
        while((at = d.line.find("cpp-tiff lending part ", at)) != std::string::npos){
            size_t part = 0, first = 0, last = 0;
            double a = 0, b = 0, c = 0, e = 0;
            int left = 0;
            const int got = std::sscanf(d.line.c_str() + at, "cpp-tiff lending part %zu: strips %zu to %zu, stored %lf, decoded %lf, frames %lf, strips left %lf, parts %d", &part, &first, &last, &a, &b, &c, &e, &left);
            const auto from = [&](const std::vector<double> &v){ return first < v.size() ? std::accumulate(v.begin() + (long)first, v.end(), 0.) : -1; };
            if(got != 8 || part != lines || first != next || a != from(stored) || b != from(decoded) || c != from(frames) || e != (double)(stored.size() - first) || left != (int)(n - part)){ same = false; if(why.empty()) why = d.line.substr(at, 200)+" for "+std::to_string(from(stored))+", "+std::to_string(from(decoded))+", "+std::to_string(from(frames)); }
            next = last;
            lines++;
            at++;
        }
        check(same && lines == n && next == stored.size(), std::string("apart, what is told of ")+x.first+(flip ? ", MATLAB's order: " : ": ")+std::to_string(lines)+" parts; "+why);
        for(auto &q : f) unlink(q.c_str());
    }
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{make(k[0], number++)};
    const Did z = reads(nullptr, "", f, k, false, s, byCpu);
    const uint64_t held = fake_used(), pinnedB = fake_pinnedheld();
    size_t n = 0;
    // (taught: once, the read whose parts were all borrowed. A no: the rest of the read by its own way, the same way and values as with 0 but in parts with
    // other borders, since those done stay done; nobody is asked again. After a no at a later part it is told as a loan of no known time)
    for(int stop = 0; stop < 5; stop++){
        const double was = reads(nullptr, "borrow:2,sayslend:1", f, k, false, s, byCpu).ok ? 0 : -1;
        Lends none;
        const Did before = reads(&none, "borrow:2,sayslend:0", f, k, false, s, byCpu);
        Lends l;
        l.gives = l.unread = true;
        l.fits = 1;
        if(stop) l.stopAt = stop == 1 ? 0 : stop == 2 ? 1 : stop == 3 ? 2 : n - 1;
        // (a busy machine makes the pause after a question in vain longer)
        usleep((useconds_t)(1000*std::max(300., pausedMs + 20)));
        const Did d = reads(&l, "borrow:2,sayslend:1,partmost:16,partsays:0", f, k, false, s, byCpu);
        if(!stop) n = l.parts.size();
        const double more = d.number("| reads ") - before.number("| reads ");
        const size_t done = stop ? l.stopAt : n;
        const bool taught = d.has("| taught |");
        // (each part's share of the time to the lender; what is taught goes with the forecast of the whole read, the one made at the first part)
        bool shares = d.number(", as with 0 ") > 0 && d.number(", zero ") == d.number(", as with 0 ");
        for(size_t i = 1; i < l.zeros.size(); i++) shares = shares && l.zeros[i] > 0 && l.zeros[i] < 0.6*l.zeros[0];
        check(was == 0 && d.ok && n > 3 && shares && l.parts.size() == (stop ? done + 1 : n) && told(l) == (stop ? each(done, " lend")+" (1/0)" : each(n)) && runsOf(d) == 1 && fake_used() == held && fake_pinnedheld() == pinnedB &&
              taught && more == 1 && d.has("lending: lent for ") == (stop > 1) && d.has(stop ? "/CPU, state" : "state"),
              std::string("apart, ")+(stop ? "a no at part "+std::to_string(done + 1)+" of "+std::to_string(n) : "every part borrowed")+": "+told(l)+", reads "+std::to_string((int)more)+" more, held "+std::to_string(fake_used())+" for "+std::to_string(held)+", pinned "+
              std::to_string(fake_pinnedheld())+" for "+std::to_string(pinnedB)+"; "+d.err+d.line);
    }
    // (a block at the second part that is too small)
    {
        Lends l;
        l.gives = l.unread = true;
        l.fits = 1;
        l.smallAt = 1;
        const Did d = reads(&l, on, f, k, false, s, byCpu);
        check(d.ok && told(l) == each(1, " lend back 2/3 (2/3)") && l.untouched() && runsOf(d) == 1, "apart, the second part's block a page too small: "+told(l)+"; "+d.err+d.line);
    }
    // (work on the caller's stream as the second part's question is put)
    {
        Lends l;
        l.gives = l.unread = true;
        l.fits = 1;
        l.twice = [&]{ if(l.parts.size() == 2) fake_kernel(s, 60, 0, 0, 0); };
        const Did d = reads(&l, on, f, k, false, s, byCpu);
        check(d.ok && told(l) == each(1, " lend back 2/11 (2/11)"), "apart, the stream busy again at the second part: "+told(l)+"; "+d.err+d.line);
    }
    // (a part whose work has not ended: the block does not go back before)
    {
        Lends l;
        l.gives = l.unread = true;
        l.fits = 1;
        int early = 0;
        l.inBack = [&]{ early += !std::equal(values.begin(), values.begin() + (long)(4*MiB/2), (const uint16_t*)(uintptr_t)out); };
        F(void, fake_late, int);
        fake_late(1);
        const Did d = reads(&l, on, f, k, false, s, byCpu);
        fake_late(0);
        check(d.ok && told(l) == each(n) && !early && l.untouched(), "apart, copies that run late: "+std::to_string(early)+" blocks back too early; "+told(l)+"; "+d.err+d.line);
    }
    // (the second part's question finds nothing: what is booked as lost is what the read took beyond its way with 0, as for any loan, its two questions among it, once, and at most 3 times that way as told, as the forecast counts one read; and all are put on one thread)
    {
        const Did before = reads(nullptr, on, f, k, false, s, byCpu);
        Lends l0;
        l0.gives = true;
        const double was = reads(&l0, "borrow:1", f, k, false, s, byCpu).number("lost ");
        Lends l;
        l.gives = l.unread = true;
        l.fits = 1;
        l.stopAt = 1;
        l.ms = 20;
        const Did d = reads(&l, on, f, k, false, s, byCpu);
        const double lost = d.number("lost ") - was;
        check(before.ok && d.ok && told(l) == each(1, " lend")+" (1/0)" && l.askers.size() == 1 && lost >= 0.99*std::min(d.number("took ") - d.number(", zero "), 3*d.number(", zero ")) && lost <= std::min(d.number("took "), 3.01*d.number(", zero ")), "apart, a no at the second part: "+std::to_string(lost)+" ms lost, "+std::to_string(l.askers.size())+" threads; "+told(l)+"; "+d.err+d.line);
    }
    // (a piece of 1 MiB, which holds none of the parts, however many: one question, the parts uncut)
    {
        Lends l;
        l.gives = l.unread = true;
        l.fits = 1;
        l.less = 4096*MiB;
        const Did d = reads(&l, on, f, k, false, s, byCpu), as0 = reads(nullptr, on, f, k, false, s, byCpu);
        check(d.ok && as0.ok && told(l) == "lend (1/10)" && d.has("a piece fits, read first: it holds no part of the read") && fake_used() == held && fake_pinnedheld() == pinnedB, "apart, a piece too small for a part: "+told(l)+"; "+d.err+d.line);
    }
    // (a damaged strip in the first part: 0's error, and in the output what 0 leaves there. In the third: 0's error; the parts before it are done, as any
    // read leaves its parts before the one that fails, so the output has nothing but the file's values and what was there before)
    const Did fine = reads(nullptr, on, f, k, false, s, byCpu);
    const std::vector<uint16_t> sound((const uint16_t*)(uintptr_t)out, (const uint16_t*)(uintptr_t)(out + 64*MiB));
    check(fine.ok, "apart, the file before it is damaged: "+fine.err);
    for(const int page : {3, 40}){
        const std::string whole = Hidden(f).held[0];
        TIFF* const t = TIFFOpen(f[0].c_str(), "r");
        TIFFSetDirectory(t, (tdir_t)page);
        const uint64_t at = TIFFGetStrileOffset(t, 5);
        TIFFClose(t);
        { std::fstream o(f[0], std::ios::binary | std::ios::in | std::ios::out); o.seekp((std::streamoff)at); o.write("\0\0\0\0", 4); }
        const Did as0 = reads(nullptr, on, f, k, false, s, byCpu);
        const std::vector<unsigned char> left((const unsigned char*)(uintptr_t)out, (const unsigned char*)(uintptr_t)(out + 64*MiB));
        Lends l;
        l.gives = l.unread = true;
        l.fits = 1;
        const Did d = reads(&l, on, f, k, false, s, byCpu);
        const uint16_t* const now = (const uint16_t*)(uintptr_t)out;
        size_t other = 0;
        for(size_t i = 0; i < sound.size(); i++) other += now[i] && now[i] != sound[i];
        const bool alike = page == 3 ? !std::memcmp(left.data(), now, left.size()) : !other;
        const size_t done = l.parts.size();
        check(!as0.ok && !d.ok && !as0.err.empty() && d.err == as0.err && alike && (page == 3 ? done == 0 && told(l) == "lend (1/10)" : done > 0 && told(l) == each(done)) && runsOf(d) == 1, "apart, a damaged strip in page "+std::to_string(page)+": "+told(l)+", "+
              (alike ? "the output as wanted" : std::to_string(other)+" values that are not the file's")+"; "+d.err+" ; as with 0: "+as0.err+" ; "+d.line);
        { std::fstream o(f[0], std::ios::binary | std::ios::in | std::ios::out); o.write(whole.data(), (std::streamsize)whole.size()); }
    }
    unlink(f[0].c_str());
    // (work that never ends in the second part's block: the block goes back as one that may still be written to, not as used)
    {
        setenv("CPPTIFF_GPU_TIMEOUT", "0.3", 1);
        Lends l;
        l.gives = l.unread = true;
        l.fits = 1;
        l.twice = [&]{ if(l.parts.size() == 2) fake_hang(1); };
        l.inBack = []{ fake_hang(0); };
        const std::string sound = make(k[0], number++);
        const Did d = reads(&l, on, {sound}, k, false, s, byCpu);
        fake_hang(0);
        unsetenv("CPPTIFF_GPU_TIMEOUT");
        unlink(sound.c_str());
        check(!d.ok && told(l) == each(1, " lend back 5/0 (5/0)") && runsOf(d) == 1, "apart, the second part's work never ends: "+told(l)+"; "+d.err+d.line);
    }
}
static void damage(){
    F(void, fake_result, long, long, size_t, size_t, size_t, int, long);
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    const std::vector<Kind> two{{32, 0, 1, false, 0, 30}, {32, 0, 1, false, 0, 34}};
    const std::vector<std::string> f{make(two[0], 0), make(two[1], 1)};
    struct Case { const char* what; size_t at, n, size; int status; bool works; };
    for(const bool batch : {false, true}) for(const Case &c : std::vector<Case>{{"a wrong size", 0, 0, 77, 0, true}, {"a status", 0, 0, 0, 12, true}, {"a mark changed", 0, 8, 0, 0, true}, {"bytes changed that are not the read's", 16, (4 << 20) + 64, 0, 0, false}}){
        warm(s);
        Lends l;
        l.gives = l.watches = true;
        l.serve = 0;
        const long strips = batch ? 64L*16 : 64L*32;
        l.inside = [&]{ fake_result(-1, strips - 1, c.at, c.n, c.size, c.status, -1); };
        l.inBack = [&]{ fake_result(-1, -1, 0, 0, 0, 0, -1); fake_log(1); };
        const Did d = batch ? reads(&l, "borrow:1", f, two, false, s, shortFree) : read(&l, "borrow:1", s);
        // (each file copied whole on the caller's stream, all of it after back)
        long whole = 0;
        for(auto &x : calls()) for(const uint64_t b : {(uint64_t)64, (uint64_t)30, (uint64_t)34}) if(x.first == "copy to "+std::to_string(b*MiB)) whole += x.second;
        fake_log(0);
        fake_block(0, 0);
        const bool named = c.works || d.err.find("The GPU decoder failed on") != std::string::npos;
        check((d.ok || !c.works) && named && told(l) == "lend back 3/0 (3/0)" && runsOf(d) == 1 && l.calledOut.empty() && whole == (batch ? 2 : 1), std::string("damage, ")+(batch ? "two files, " : "")+c.what+": "+told(l)+", "+std::to_string(whole)+
              " files copied after it, out:"+l.calledOut+"; "+d.err);
    }
    for(auto &q : f) unlink(q.c_str());
}
static void inside(){
    setenv("CPPTIFF_GPU_TIMEOUT", "8", 1);
    warm();
    Ptr o[3];
    fake_free(4096*MiB);
    for(Ptr &x : o) if(cuMemAlloc_v2(&x, Z*MiB)) check(false, "inside: no memory");
    const auto deep = [&](const char* when){
        for(int what = 0; what < 2; what++){
            const auto t = Clock::now();
            Lends in; S s; s.lender = &in;
            std::string err;
            const uint8_t bad = !what ? gpuReadTiff({GpuTiffRead{path, {0, 4}, (void*)(uintptr_t)o[0]}}, false, nullptr, 1, err, &s)
                                      : gpuWriteTiff((folder+"/ask_inside.tif").c_str(), (void*)(uintptr_t)out, X, Y, 2, 16, 1, 1, "zstd", "w", false, 0, nullptr, 1, err);
            check(!bad && !in.asked && since(t) < 4000, std::string("inside, ")+(what ? "a write" : "a read")+" made in "+when+": "+std::to_string((int)since(t))+" ms, asked "+std::to_string(in.asked)+"; "+err);
        }
    };
    // (another thread's read that needs more than there is and may not go to the CPU: it waits for its turn, and the gate is up)
    std::thread other;
    std::string otherErr;
    int otherAsked = -1;
    Lends l;
    l.gives = true;
    l.inside = [&]{
        other = std::thread([&]{
            cuCtxSetCurrent(ctx);
            setenv("CPPTIFF_GPU_STRICT", "1", 1);
            Lends w; S s; s.lender = &w;
            gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)o[1]}}, false, nullptr, 1, otherErr, &s);
            otherAsked = w.asked;
        });
        fake_free(1*MiB);
        afterPause();
        setenv("CPPTIFF_GPU_STRICT", "0", 1);
        fake_free(shortFree);
        deep("lend");
    };
    l.inBack = [&]{ deep("back"); };
    const Did d = read(&l, "borrow:1");
    check(d.ok && l.state == S::Used, "inside: the read that asked: "+told(l)+d.err);
    if(other.joinable()) other.join();
    check(otherAsked == 0, "inside: the read that waited asked nobody: "+std::to_string(otherAsked)+", "+otherErr);
    // (a read with room, begun while lend waits, ends before it)
    Lends slow;
    slow.gives = true;
    bool ended = false;
    std::string err;
    slow.inside = [&]{ fake_free(4096*MiB); std::thread([&]{ cuCtxSetCurrent(ctx); ended = !gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)o[2]}}, false, nullptr, 1, err); }).join(); fake_free(shortFree); };
    const Did e = read(&slow, "borrow:1");
    check(e.ok && ended && right(o[2]), "inside: another's read with room while lend waits: "+err+e.err+told(slow));
    unlink((folder+"/ask_inside.tif").c_str());
}
static void strictly(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    setenv("CPPTIFF_GPU_STRICT", "1", 1);
    setenv("CPPTIFF_GPU_TEST_NO_CPU", "1", 1);
    int number = 0;
    for(const uint32_t rows : {3u, 7u, 16u, 45u, 100u, 256u, 512u}) for(const int raw : {0, 17}){
        const Kind k{rows, 0, 1, rows == 45, raw, 57};
        const std::string f = make(k, number++);
        std::string why;
        bool good = true;
        for(int way = 0; way < 3; way++){
            Lends l;
            l.gives = way > 0;
            l.serve = 9;
            const Did d = reads(&l, way == 1 ? "borrow:1,lentless:200000" : "borrow:1", {f}, {k}, rows == 7, s, shortFree);
            const bool fine = d.ok && l.asked == 1 && l.state == (uint64_t)(way == 0 ? S::Nothing : way == 1 ? S::Unused : S::Used);
            if(!fine) why += "; way "+std::to_string(way)+": "+told(l)+d.err+d.line;
            good = good && fine;
        }
        check(good, "strict, strips of "+std::to_string(rows)+" rows"+(raw ? ", some raw" : "")+why);
        unlink(f.c_str());
    }
}
static void threads(){
    warm();
    const Kind k{16, 0, 1, false, 0, 24};
    const std::string f = make(k, 0);
    fake_free(4096*MiB);
    std::vector<Ptr> o(8), b(8);
    for(int i = 0; i < 8; i++) if(cuMemAlloc_v2(&o[i], 24*MiB) || cuMemAlloc_v2(&b[i], 160*MiB)) check(false, "threads: no memory");
    for(const int n : {4, 8}) for(const uint64_t freeB : {16*MiB, 30*MiB}){
        int wrong = 0, borrowed = 0, without = 0, unpaired = 0;
        std::string err;
        for(int round = 0; round < 50; round++){
            gpuReleaseTiffBuffers();
            fake_free(freeB);
            setenv("CPPTIFF_GPU_TEST_FAIL", "countcold:1,borrow:1", 1);
            std::vector<std::thread> t;
            std::atomic<int> bad{0}, lent{0}, pairs{0};
            std::atomic<bool> go{false};
            std::mutex m;
            const auto one = [&](const int i){
                cuCtxSetCurrent(ctx);
                Lends l;
                l.gives = i % 2 == 0;
                l.mine = b[(size_t)i];
                if(!i) l.inside = [&]{ go = true; };
                S s; s.lender = &l;
                std::string e;
                const uint8_t r = gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)o[(size_t)i]}}, false, nullptr, 1, e, &s);
                if(!i) go = true;
                if(r || !holds(o[(size_t)i], k, false)){ bad++; std::lock_guard<std::mutex> g(m); err = e; }
                lent += l.state == S::Used;
                pairs += l.back_ != (l.gives ? l.asked : 0);
            };
            t.emplace_back(one, 0);
            while(!go) usleep(50);
            for(int i = 1; i < n; i++) t.emplace_back(one, i);
            for(auto &x : t) x.join();
            wrong += bad; borrowed += lent; without += !lent; unpaired += pairs;
        }
        gpuReleaseTiffBuffers();
        check(!wrong && !without && !unpaired, "threads: "+std::to_string(n)+", "+std::to_string(freeB >> 20)+" MiB free, 50 rounds: "+std::to_string(wrong)+" wrong, "+std::to_string(borrowed)+" borrowed, "+std::to_string(without)+
              " rounds without, "+std::to_string(unpaired)+" not given back once; "+err);
    }
    unlink(f.c_str());
}
static void behind(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    // (its bytes come at the kernel's end: ends early and late in the read)
    for(int k = 0; k < 12; k++){
        Lends l;
        l.gives = true;
        l.serve = k % 3 * 4;
        l.watches = true;
        l.inside = [&]{ fake_kernel(s, k < 3 ? 3 : k < 6 ? 10 : k < 9 ? 25 : 50, block, blockBytes, 9); };
        const Did d = read(&l, "borrow:1", s);
        fake_log(0);
        check(d.ok && l.state == S::Used && !fake_misplaced() && fake_inblock(), "behind: a kernel that writes the block, queued before it was lent: "+told(l)+d.err+", "+std::to_string(fake_misplaced())+" "+fake_wrong());
        fake_block(0, 0);
    }
    setenv("CPPTIFF_GPU_TIMEOUT", "0.4", 1);
    for(int k = 0; k < 2; k++){
        Lends l;
        l.gives = true;
        l.inside = [&]{ fake_kernel(s, 900, 0, 0, 0); };
        const Did d = read(&l, "borrow:1", s);
        check(d.ok && l.state == S::Used, "behind: a kernel longer than the time limit: "+told(l)+d.err);
    }
}
static void once(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{path};
    warm(s);
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    // (idle: the library holds the buffers of a read before)
    for(const bool idle : {false, true}) for(int way = 0; way < 5; way++){
        const auto prepare = [&]{
            gpuReleaseTiffBuffers();
            if(!idle) return;
            // (the forecast taught that a block is faster: by itself it says that the way with idle buffers is)
            for(int i = 0; i < 6; i++){
                Lends t;
                t.gives = i % 2;
                reads(&t, i % 2 ? "borrow:1,sayslend:1,fixzero:200,fixlent:20" : "borrow:1,sayslend:0,fixzero:200,fixlent:20", f, k, false, s, shortFree);
            }
            fake_free(4096*MiB);
            setenv("CPPTIFF_GPU_TEST_FAIL", "", 1);
            std::string e;
            if(gpuReadTiff({GpuTiffRead{path, {0, 20}, (void*)(uintptr_t)out}}, false, s, 2, e)) check(false, "once: "+e);
        };
        prepare();
        S plain, given;
        const Did z = reads(nullptr, "", f, k, false, s, shortFree, &plain);
        const uint64_t pinnedB = fake_pinnedheld();
        // (and it is told no less than one with room, which goes in one part: a caller takes the next read's block from that, which would else be as small as the
        // parts it was cut to. Its own plan, for little free memory, is of two parts, which need a little more together)
        if(!idle && !way){
            S roomy;
            gpuReleaseTiffBuffers();
            const Did r = reads(nullptr, "", f, k, false, s, 4096*MiB, &roomy);
            check(r.ok && plain.needed >= roomy.needed && plain.needed < roomy.needed + roomy.needed/10, "once: a read short of memory is told that it needs "+std::to_string(plain.needed >> 20)+" MiB, one with room "+std::to_string(roomy.needed >> 20));
        }
        prepare();
        Lends l;
        l.when = S::AskAlways;
        l.gives = way > 0;
        l.serve = way == 3 ? 0 : 9;
        l.watches = way > 0;
        const uint64_t before = fake_used();
        const Did d = reads(&l, way == 1 ? "borrow:1,lentless:200000" : way == 4 ? "borrow:1,lent:0" : "borrow:1", f, k, false, s, shortFree, &given);
        fake_log(0);
        // (no more pinned memory after a no than after a call that asks nobody)
        if(way == 0) check(fake_pinnedheld() <= pinnedB, "once, a no"+std::string(idle ? ", idle buffers" : "")+": "+std::to_string(fake_pinnedheld())+" pinned bytes for "+std::to_string(pinnedB));
        const char* const want = way == 0 ? "lend (1/0)" : way == 1 ? "lend back 2/3 (2/3)" : way == 4 ? "lend back 2/0 (2/0)" : "lend back 3/0 (3/0)";
        check(z.ok && d.ok && told(l) == want && l.calledOut.empty() && given.needed == plain.needed && !given.used && ((way && way != 1) || d.has("through pinned memory") == z.has("through pinned memory")) && (way < 2 || (fake_used() <= before && !fake_misplaced() && l.untouched())), "once, "+std::string(idle ? "idle buffers, " : "")+"way "+std::to_string(way)+
              ": "+told(l)+", needed "+std::to_string(given.needed >> 20)+" for "+std::to_string(plain.needed >> 20)+", out:"+l.calledOut+", held "+std::to_string(fake_used())+" before "+std::to_string(before)+"; "+d.err+d.line);
        fake_block(0, 0);
    }
    // (a read of many parts: planned anew for the question's offers. Asked and lent nothing it is told what one that asks nobody is)
    {
        const std::vector<std::string> many(3, path);
        const std::vector<Kind> kinds(3, k[0]);
        S plain, given;
        const Ptr was = out;
        fake_free(4096*MiB);
        if(cuMemAlloc_v2(&out, 3*Z*MiB)) check(false, "once: no memory for 3 files");
        gpuReleaseTiffBuffers();
        const Did z = reads(nullptr, "", many, kinds, false, s, shortFree, &plain);
        gpuReleaseTiffBuffers();
        Lends l;
        l.when = S::AskAlways;
        l.gives = false;
        const Did d = reads(&l, "borrow:1,sayslend:1", many, kinds, false, s, shortFree, &given);
        cuMemFree_v2(out);
        out = was;
        check(z.ok && d.ok && l.asked == 1 && !l.offers.empty() && plain.needed && given.needed == plain.needed,
              "once, 3 files, a no: needed "+std::to_string(given.needed >> 20)+" for "+std::to_string(plain.needed >> 20)+", offered "+std::to_string(l.offers.empty() ? 0 : l.offers[0].bytes >> 20)+"; "+d.err+d.line);
    }
    // (a loan after reads that were lent nothing: the same offers, the same block used and the same need told as after none)
    for(const uint64_t when : {(uint64_t)S::ByForecast, (uint64_t)S::AskAlways}){
        std::string seen[3];
        int i = 0;
        for(const int refusals : {0, 1, 20}){
            gpuReleaseTiffBuffers();
            std::string &t = seen[i++];
            for(int n = 0; n <= refusals; n++){
                Lends l;
                l.when = when;
                l.gives = n == refusals;
                S given;
                const Did d = reads(&l, "borrow:1,sayslend:1", f, k, false, s, shortFree, &given);
                if(n < refusals && d.ok && l.asked == 1) continue;
                t = !d.ok ? d.err : n < refusals ? "refused read "+std::to_string(n)+" asked "+std::to_string(l.asked)+" times" : "";
                if(!t.empty()) break;
                for(const S::Offer &o : l.offers) t += " "+std::to_string(o.bytes);
                t += ", "+told(l)+", needed "+std::to_string(given.needed)+", wants "+std::to_string((int)d.number("wants "));
            }
        }
        check(!seen[0].empty() && seen[0].find("lend back 3/0") != std::string::npos && seen[1] == seen[0] && seen[2] == seen[0],
              std::string("once, a loan after reads lent nothing, the lender asked ")+(when == S::AskAlways ? "always" : "by the forecast")+": after 0"+seen[0]+"; 1"+seen[1]+"; 20"+seen[2]);
    }
    // (from the least free memory with which the read's buffers fit to that which leaves the driver its share too, by whole parts and part by part)
    for(const char* on : {"borrow:1", "borrow:1,partmost:16"}){
        std::string off;
        int lent = 0;
        for(int i = -4; i < 24; i++){
            gpuReleaseTiffBuffers();
            S plain, given;
            const Did w = reads(nullptr, "", f, k, false, s, 4096*MiB, &plain);
            const uint64_t freeB = plain.needed + i*(int64_t)MiB;
            gpuReleaseTiffBuffers();
            const Did z = reads(nullptr, "", f, k, false, s, freeB, &plain);
            gpuReleaseTiffBuffers();
            Lends l;
            l.when = S::AskAlways;
            l.gives = true;
            const Did d = reads(&l, on, f, k, false, s, freeB, &given);
            lent += l.state == S::Used;
            if(!w.ok || !z.ok || !d.ok || given.needed != plain.needed || given.used) off += " "+std::to_string(i)+": "+std::to_string(given.needed >> 20)+" for "+std::to_string(plain.needed >> 20)+z.err+d.err;
        }
        check(off.empty() && lent > 4, "once, "+std::string(on)+": what the caller is told that the read needs, around the memory it needs, "+std::to_string(lent)+" of 28 lent to:"+off);
    }
    // (the parts told are those cut by what is free once the library lets its own go, as they are then: at most one more, where only the rest is cut)
    for(const uint64_t freeB : {4*MiB, 16*MiB}){
        gpuReleaseTiffBuffers();
        fake_free(4096*MiB);
        setenv("CPPTIFF_GPU_TEST_FAIL", "", 1);
        std::string e;
        const bool ok = !gpuReadTiff({GpuTiffRead{path, {0, 20}, (void*)(uintptr_t)out}}, false, s, 2, e);
        Lends l;
        l.when = S::AskAlways;
        const Did d = reads(&l, "borrow:1", f, k, false, s, freeB);
        const double toldN = d.number("own parts "), ran = std::atof(d.line.c_str() + std::min(d.line.size(), d.line.find("/", d.line.find("own parts ")) + 1));
        check(ok && d.ok && l.asked == 1 && ran > 1 && std::abs(toldN - ran) <= 1, "once, "+std::to_string(freeB/MiB)+" MiB free beside the library's own: told "+std::to_string((int)toldN)+", ran "+std::to_string((int)ran)+"; "+e+d.err+d.line);
    }
    // (with room: asked nothing)
    Lends l;
    l.when = S::AskAlways;
    l.gives = true;
    S given;
    const Did d = reads(&l, "borrow:1", f, k, false, s, 4096*MiB, &given);
    check(d.ok && !l.asked, "once: a read with room: "+told(l)+d.line);
}
// (a capture of another stream, by another thread, that begins before the read and ends after it: with the buffers that the library lets go of once the block is back)
static void captured(){
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{path};
    void *mine = nullptr, *other[2];
    cuStreamCreate(&mine, 1);
    for(int b = 0; b < 2; b++) cuStreamCreate(&other[b], b ? 0 : 1);
    warm(mine);
    for(const bool always : {false, true}) for(int mode = 0; mode < 3; mode++) for(const bool blocks : {false, true}){
        const auto prepare = [&]{
            gpuReleaseTiffBuffers();
            fake_free(4096*MiB);
            setenv("CPPTIFF_GPU_TEST_FAIL", "", 1);
            std::string e;
            // (idle: the buffers of a read before; of a few slices where by them the read would have room)
            if(gpuReadTiff({GpuTiffRead{path, {0, always ? 20u : 2u}, (void*)(uintptr_t)out}}, false, mine, 2, e)) check(false, "captured: "+e);
        };
        const char* const hooks = always ? "borrow:2,sayslend:1" : "borrow:1,sayslend:1";
        uint64_t after[2] = {0, 0};
        std::string why;
        bool good = true;
        for(const bool capturing : {false, true}){
            prepare();
            std::atomic<int> step{0};
            bool whole = true;
            std::thread t([&]{
                if(!capturing) return;
                cuCtxSetCurrent(ctx);
                cuStreamBeginCapture_v2(other[blocks], mode);
                step = 1;
                while(step != 2) usleep(100);
                void* g = nullptr;
                whole = !cuStreamEndCapture(other[blocks], &g) && g;
            });
            while(capturing && step != 1) usleep(100);
            Lends l;
            l.gives = l.watches = true;
            l.when = always ? S::AskAlways : S::ByForecast;
            const Did d = reads(&l, hooks, f, k, false, mine, shortFree);
            fake_log(0);
            after[capturing] = fake_used();
            step = 2;
            t.join();
            good = good && d.ok && whole && l.state == S::Used && l.calledOut.empty();
            why += (whole ? " whole, " : " SPOILED, ")+told(l)+l.calledOut+d.err+(l.asked ? "" : d.line)+";";
        }
        check(good && after[0] == after[1], "captured, "+std::string(always ? "asked always, " : "")+"mode "+std::to_string(mode)+(blocks ? ", blocking" : "")+":"+why+" held "+std::to_string(after[0])+" and "+std::to_string(after[1]));
    }
}
static void locks(){
    warm();
    for(const char* hooks : {"borrow:1,heldlocks:0", "borrow:1,heldlocks:0,lent:2"}) for(const bool always : {false, true}){
        Lends l;
        l.gives = true;
        l.when = always ? S::AskAlways : S::ByForecast;
        S given;
        const Did d = reads(&l, hooks, {path}, {{16, 0, 1, false, 0, 64}}, false, nullptr, shortFree, &given);
        check(d.ok && d.has("held: asked: none; back: none; |"), std::string("locks, ")+hooks+": "+d.err+d.line);
    }
    // (two files, and what the first read of a process that asks finds)
    {
        const std::vector<Kind> two{{32, 0, 1, false, 0, 30}, {0, 256, 1, true, 0, 34}};
        const std::vector<std::string> f{make(two[0], 0), make(two[1], 1)};
        Lends l;
        l.gives = true;
        const Did d = reads(&l, "borrow:1,heldlocks:0", f, two, true, nullptr, shortFree);
        check(d.ok && d.has("held: asked: none; back: none; |"), "locks, two files: "+d.err+d.line);
        for(auto &q : f) unlink(q.c_str());
    }
    // (a new lock in the GPU sources: into heldLocks in gpucommon.cpp, and its number here. Not looked at: the fork handling's, held only while a thread starts, the
    // lender's thread's, let go as the lender is called, planRead's own, which ends with it, and gpuroom.h's, held for its lists alone and let go before anything is called)
    int found = 0;
    std::string where;
    for(const char* name : {"gpureadtiff.cpp", "gpuwritetiff.cpp", "lendask.h", "forksafety.cpp", "gpu/gpucommon.h", "gpu/gpucommon.cpp", "gpu/cudaapi.h", "gpu/cudaapi.cpp", "gpu/lender_form.h", "gpu/lendkept.h", "gpu/lateaccount.h", "gpu/gpuroom.h"}){
        FILE* const file = std::fopen((std::string(GPUASK_SOURCES)+"/"+name).c_str(), "r");
        if(!file){ check(false, std::string("locks: no ")+name); continue; }
        char line[4096];
        int here = 0;
        while(std::fgets(line, sizeof line, file)){
            for(const char* at = line; (at = std::strstr(at, "std::")); ){
                at += 5;
                size_t n = 0;
                for(const char* kind : {"mutex ", "timed_mutex ", "recursive_mutex ", "shared_mutex ", "recursive_timed_mutex "}) if(!std::strncmp(at, kind, std::strlen(kind))) n = std::strlen(kind);
                if(!n) continue;
                const char* q = at + n;
                const size_t w = std::strspn(q, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789");
                here += w && (q[w] == ';' || q[w] == '[');
            }
        }
        std::fclose(file);
        found += here;
        if(here) where += std::string(" ")+name+" "+std::to_string(here);
    }
    check(found == 16, "locks: "+std::to_string(found)+" locks declared in the GPU sources:"+where);
}

// A read that borrows goes as with 0 from time to time, to compare. Where that read's time cannot be told, the reads after it borrow all the same: 40 of them
static void due(){
    const auto fake_reset = (void(*)())fn("fake_reset");
    // (strips, which the CPU takes where memory is short, and tiles, which it does not)
    const std::vector<Kind> kinds{{16, 0, 1, false, 0, 64}, {0, 256, 1, false, 0, 64}};
    const std::vector<std::string> files{make(kinds[0], 990), make(kinds[1], 991)};
    const auto fake_refuse = (void(*)(long, long))fn("fake_refuse");
    const std::string fixed = "borrow:2,fixzero:900,fixlent:300";
    // (what keeps such a read from being told: nothing, its files' storage; nothing, and GPU memory that is there as counted but that the driver refuses, so that it goes by the CPU)
    const char* const what[] = {"strips, told", "strips, it waits for its storage", "tiles, told", "tiles, it goes another way than told"};
    int first = 0;
    for(int w = 0; w < 4; w++){
        const std::vector<Kind> k{kinds[w/2]};
        const std::vector<std::string> f{files[w/2]};
        if(w % 2 == 0) first = 0;
        // (a read that waits for its files' storage by itself teaches nothing, and the reads after it go by other numbers: then the scene begins anew, as it does where another read is due than in the pair's first)
        int number = 0, waited = 0;
        std::string moved;
        for(int go = 0; go < 6; go++){
        if(number && number != first){ moved += " "+std::to_string(first)+" for "+std::to_string(number); first = number; }
        number = 0;
        fake_reset();
        cuCtxSetCurrent(ctx);
        void* s = nullptr;
        cuStreamCreate(&s, 1);
        // (the output and the lender's block went with the context)
        fake_free(4096*MiB);
        if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "due: no memory"); return; }
        warm(s);
        int borrowed = 0, after = 0, wrong = 0, untold = 0;
        std::string whys, line;
        int run = 0;
        std::string runs;
        waited = 0;
        for(int i = 0; i < 200 && after < (w == 1 ? 120 : 40); i++){
            // (from the read that is due on, by its number)
            const bool from = first && i >= first;
            Lends l;
            l.gives = true;
            if(from && w == 3) fake_refuse(0, 1 << 30);
            const Did d = reads(&l, (fixed + (from && w == 1 ? ",readin:0" : "")).c_str(), f, k, false, s, 20*MiB);
            fake_refuse(0, 0);
            if(w % 2 && i <= first && d.has("to compare with") != (i == first)){ number = i < first ? i : first + 1; break; }
            if(!from && d.has("it waited for its storage")){ number = first; waited = 1; break; }
            if(from && !line.size()) line = d.line;
            wrong += !d.ok;
            const bool lent = l.state == (uint64_t)S::Used || l.state == (uint64_t)S::Again;
            if(from){ if(!lent) run++; else if(run){ runs += " "+std::to_string(run); run = 0; } }
            if(from && i > first){ after++; borrowed += lent; untold += !lent && !d.has("| taught"); }
            const size_t why = d.line.find("| borrow: ") == std::string::npos ? d.line.find("| as with 0: ") : d.line.find("| borrow: ");
            if(whys.size() < 1500) whys += " "+std::to_string(i)+(lent ? ":lent" : ":")+(lent || why == std::string::npos ? "" : d.line.substr(why + 2, d.line.find(',', why) - why - 2))+(i < 40 && !d.has("| taught") ? " (not told)" : "");
            if(w % 2 == 0 && !first && i && d.has("to compare with")) first = i;
        }
        if(number || waited){ if(w % 2 == 0) first = 0; continue; }
        check(first > 0 && after == (w == 1 ? 120 : 40) && !wrong && (w == 1 ? runs == " 9 2 1 1" : borrowed >= 38), std::string("due, ")+what[w]+": read "+std::to_string(first)+" is due to compare"+(moved.empty() ? moved : " (the numbers changed:"+moved+")")+", "+std::to_string(borrowed)+" of the "+std::to_string(after)+" after it borrow, as with 0 one after another"+runs+", "+std::to_string(untold)+" go as with 0 and are not told, "+std::to_string(wrong)+" wrong;"+whys+"\n     "+line);
        break;
        }
        if(number || waited) check(false, std::string("due, ")+what[w]+": six times a read waited for its storage, or another was due:"+moved);
    }
    for(auto &x : files) unlink(x.c_str());
}
// With CPPTIFF_GPU_STRICT a read of the forecast's that fits by the free memory, but that the driver refuses: it fails, and the next of its size asks. Once one was served without a loan, the forecast decides again
static void refusedThen(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    const auto fake_refuse = (void(*)(long, long))fn("fake_refuse");
    setenv("CPPTIFF_GPU_STRICT", "1", 1);
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{make(k[0], 996)};
    std::string did;
    bool ok = true;
    // (0: it is refused; 1 to 6: refused still, but lent to; 7: nothing is refused any more, and nothing lent; 8: nor. The forecast lets none of them ask: it has learnt nothing yet)
    for(int i = 0; i < 9; i++){
        Lends l;
        l.gives = i < 7;
        fake_refuse(0, i < 7 ? 1 << 30 : 0);
        const Did d = reads(&l, "borrow:2,fixzero:900,fixlent:300", f, k, false, s, 100*MiB);
        fake_refuse(0, 0);
        const bool fine = !i ? !d.ok && !l.asked && d.err.find("Not enough GPU memory") != std::string::npos : d.ok && l.asked == (i < 8) && (i > 6 || l.state == (uint64_t)S::Used);
        ok = ok && fine;
        if(!fine || i == 1) did += "\n     "+std::to_string(i)+": "+(d.ok ? "right" : d.err)+", asked "+std::to_string(l.asked)+", "+d.line;
    }
    // (the same where the read that is refused is the comparison that is due after reads that borrowed: found first with nothing refused, by its number. That may be one earlier or later the next time, as a read that waited for its files' storage teaches nothing: then again, with the number seen)
    int first = 0, borrowed = 0, moved = 0;
    std::string then;
    for(int pass = 0; pass < 2 && moved < 6; pass++){
        ((void(*)())fn("fake_reset"))();
        cuCtxSetCurrent(ctx);
        void* t = nullptr;
        cuStreamCreate(&t, 1);
        fake_free(4096*MiB);
        if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "refusedthen: no memory"); return; }
        warm(t);
        for(int i = 0; i < 100 && (pass ? first && i <= first + 6 : !first); i++){
            Lends l;
            l.gives = true;
            const bool from = pass && i >= first;
            fake_refuse(0, from ? 1 << 30 : 0);
            const Did d = reads(&l, "borrow:2,fixzero:900,fixlent:300", f, k, false, t, 100*MiB);
            fake_refuse(0, 0);
            if(!pass){ if(i && d.has("to compare with")) first = i; continue; }
            if(i < first ? d.has("to compare with") : i == first && l.asked){ first = i < first ? i : first + 1; moved++; pass = 0; break; }
            const bool lent = d.ok && (l.state == (uint64_t)S::Used || l.state == (uint64_t)S::Again);
            if(i == first && (d.ok || l.asked || d.err.find("Not enough GPU memory") == std::string::npos)) then += "\n     "+std::to_string(i)+", due: "+(d.ok ? "right" : d.err)+", asked "+std::to_string(l.asked)+", "+d.line;
            if(i > first){ borrowed += lent; if(!lent) then += "\n     "+std::to_string(i)+": "+(d.ok ? "right" : d.err)+", asked "+std::to_string(l.asked)+", "+d.line; }
        }
    }
    check(first > 0 && moved < 6 && borrowed == 6 && then.empty(), "refusedthen: read "+std::to_string(first)+" ("+std::to_string(moved)+" times another than before) is due to compare and refused memory, of the six after it "+std::to_string(borrowed)+" borrow and are right"+then);
    setenv("CPPTIFF_GPU_STRICT", "0", 1);
    unlink(f[0].c_str());
    check(ok, "refusedthen: a strict read that the driver refuses memory, six more that are lent some, and two with none refused: "+did);
}
// What a read puts into the account of what borrowing may cost, judged on whole reads: a loan whose run failed and was made again once, with all of its run and its question in it, and two
// questions in vain of one read once, with the time of both
static void booked(){
    warm(nullptr);
    for(const int how : {0, 1}){
        Lends l;
        l.ms = 40;
        l.gives = true;
        const Did a = read(&l, "borrow:1");
        const Did b = read(&l, how ? "borrow:1,lent:0" : "borrow:1,lent:2");
        const double more = b.number("lost ") - a.number("lost "), run = b.number("booked run "), end = b.number("end "), took = b.number("question ");
        // (the second run is told nowhere, nor is the read a comparison: the account grows by the first run alone, and nothing else changes)
        check(a.ok && b.ok && l.asked == 2 && l.state == (uint64_t)(how ? S::Unused : S::Again) && runsOf(b) == 2 && b.has("| it failed |") && run >= 40 && run >= took && run < end && std::fabs(run - b.number("(first run ")) < 0.002 && std::fabs(more - run) < 0.01 && !b.has("booked question") &&
              b.number("spent ") == a.number("spent ") && b.number("| reads ") == a.number("| reads "),
              std::string("booked, a loan that failed ")+(how ? "before" : "after")+" its block was used: "+std::to_string(more)+" ms more lost, its first run "+std::to_string(run)+" of "+std::to_string(end)+" ms, the question "+std::to_string(took)+": "+b.err+b.line+"; the read before it: "+a.line);
    }
    {
        // (the pause after such a loan goes by all of the run that failed, not by the question alone, which here takes next to nothing)
        Lends l;
        l.gives = true;
        ((void(*)())fn("fake_reset"))();
        cuCtxSetCurrent(ctx);
        void* s = nullptr;
        cuStreamCreate(&s, 1);
        fake_free(4096*MiB);
        if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "booked: no memory"); return; }
        warm(s);
        const Did d = read(&l, "borrow:1,lent:2", s);
        const double run = d.number("booked run "), took = d.number("question "), pause = d.number("pause ");
        check(d.ok && l.asked == 1 && run > 2*took && pause >= std::min(5000.0, 50*run) - 1, "booked, the pause after a loan whose run failed: "+std::to_string(pause)+" ms, the run "+std::to_string(run)+", its question "+std::to_string(took)+": "+d.err+d.line);
    }
    for(const int how : {0, 1}){
        // (every loan fails so: what that costs ends the asking, 20 ms or 2 % of the time, not the pauses, which are waited for here)
        const std::vector<Kind> k{{16, 0, 1, false, 0, 4}};
        const std::vector<std::string> f{make(k[0], 993)};
        ((void(*)())fn("fake_reset"))();
        cuCtxSetCurrent(ctx);
        void* s = nullptr;
        cuStreamCreate(&s, 1);
        fake_free(4096*MiB);
        if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "booked: no memory"); return; }
        warm(s);
        const std::string hooks = "borrow:2,fixzero:15,fixlent:5";
        bool right = true;
        double before = 0, most = 0, lost = 0, spent = 0;
        for(int i = 0, used = 0; i < 400 && used < 3; i++){
            Lends l;
            l.gives = true;
            const Did d = reads(&l, hooks.c_str(), f, k, false, s, 2*MiB);
            right = right && d.ok;
            used += l.state == (uint64_t)S::Used;
            before = d.number("lost ");
        }
        int asked = 0, last = -1;
        std::string line;
        for(int i = 0; i < 60; i++){
            Lends l;
            l.gives = true;
            l.ms = 8;
            const Did d = reads(&l, (hooks+(how ? ",lent:0" : ",lent:2")).c_str(), f, k, false, s, 2*MiB);
            right = right && d.ok && (!l.asked || runsOf(d) == 2);
            if(l.asked){ asked++; last = i; most = std::max(most, d.number("booked run ")); usleep((useconds_t)(1000*std::max(0.0, d.number("pause ")) + 5000)); }
            lost = d.number("lost ") - before;
            spent = d.number("spent ");
            line = d.line;
        }
        unlink(f[0].c_str());
        check(right && asked >= 2 && last < 40 && lost <= 20 + 0.02*spent + most, std::string("booked, 60 reads whose loans all fail ")+(how ? "before" : "after")+" their block is used: "+std::to_string(asked)+" were lent to, the last at read "+
              std::to_string(last + 1)+", "+std::to_string(lost)+" ms lost, "+std::to_string(most)+" at most at once, of "+std::to_string(spent)+": "+line);
    }
    {
        // (what 0 is told to take is as before such a loan, and the next loan comes as soon, whether it failed after its block was used or before)
        const std::vector<Kind> k{{16, 0, 1, false, 0, 4}};
        const std::vector<std::string> f{make(k[0], 994)};
        int next[2] = {0, 0};
        double told[2][2] = {}, lost[2][2] = {{-1, -1}, {-1, -1}};
        bool right = true;
        std::string lines;
        for(const int how : {0, 1}){
            ((void(*)())fn("fake_reset"))();
            cuCtxSetCurrent(ctx);
            void* s = nullptr;
            cuStreamCreate(&s, 1);
            fake_free(4096*MiB);
            if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "booked: no memory"); return; }
            warm(s);
            const std::string hooks = "borrow:2,fixzero:15,fixlent:5";
            bool failed = false;
            for(int i = 0, used = 0; i < 1000 && !next[how]; i++){
                Lends l;
                l.gives = true;
                const bool now = used == 3 && !failed;
                const Did d = reads(&l, (hooks+(now ? how ? ",lent:0" : ",lent:2" : "")).c_str(), f, k, false, s, 2*MiB);
                right = right && d.ok;
                if(now && l.asked){
                    failed = runsOf(d) == 2;
                    right = right && failed && l.state == (uint64_t)(how ? S::Unused : S::Again);
                    told[how][0] = d.number("zero ") - d.number("before ");
                    lost[how][0] = d.number("lost ");
                    lines += "\n     "+d.line;
                    usleep((useconds_t)(1000*std::max(0.0, d.number("pause ")) + 5000));
                    used = -1;
                    continue;
                }
                if(failed && !told[how][1]) told[how][1] = d.number("zero ") - d.number("before ");
                // (what later reads that are lent to, or go as with 0, leave as it is)
                if(failed) lost[how][1] = std::max(lost[how][1], d.number("lost "));
                if(failed) used--;
                if(l.state == (uint64_t)S::Used){ if(failed) next[how] = -used - 1; else used++; }
            }
        }
        unlink(f[0].c_str());
        const bool same = std::fabs(told[0][1] - told[0][0]) < 0.05 && std::fabs(told[1][1] - told[1][0]) < 0.05;
        check(right && same && next[0] > 0 && next[1] > 0 && next[1] <= next[0] && std::fabs(lost[0][1] - lost[0][0]) < 0.001 && std::fabs(lost[1][1] - lost[1][0]) < 0.001, "booked, after a loan that failed after its block was used and one that failed before: 0 told to take "+std::to_string(told[0][0])+" ms, then "+std::to_string(told[0][1])+
              ", and "+std::to_string(told[1][0])+", then "+std::to_string(told[1][1])+"; lost "+std::to_string(lost[0][0])+", then "+std::to_string(lost[0][1])+", and "+std::to_string(lost[1][0])+", then "+std::to_string(lost[1][1])+"; the next loan at read "+std::to_string(next[0])+" and "+std::to_string(next[1])+lines);
    }
    {
        // (so little free that it goes by the CPU: the pinned buffer holds its strips, and the lender is asked once more when they are read)
        const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
        const std::vector<std::string> f{make(k[0], 995)};
        Lends l;
        l.ms = 30;
        l.unread = true;
        const Did a = reads(&l, "borrow:1", f, k, false, nullptr, 20*MiB);
        l.did.clear();
        const Did b = reads(&l, "borrow:1", f, k, false, nullptr, 20*MiB);
        unlink(f[0].c_str());
        const double more = b.number("lost ") - a.number("lost ");
        const double both = b.number("booked question ");
        check(a.ok && b.ok && l.did == "lend lend" && both >= 60 && both < 100 && std::fabs(more - both) < 0.01 && std::fabs(both - b.number(", question ")) < 0.01, "booked, two questions of a read: "+l.did+", "+std::to_string(more)+" ms more lost: "+b.err+b.line);
    }
    {
        // (as above, but the pinned buffer does not hold the strips: the read asks for each part, and the first part's question, a short one, is refused. Both are booked, once, and both
        // are what the pause goes by, whether the refusal is for want of memory or, the second time in a row, for the program's other threads)
        const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
        const std::vector<std::string> f{make(k[0], 996)};
        {
            // (and one whose parts are lent for until the third is refused: what its askings cost is in the time of a read that borrowed, which the forecast is told, so none of it is booked
            // here a second time, and the pause goes by the refused question alone)
            ((void(*)())fn("fake_reset"))();
            cuCtxSetCurrent(ctx);
            void* s = nullptr;
            cuStreamCreate(&s, 1);
            fake_free(4096*MiB);
            if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "booked: no memory"); return; }
            warm(s);
            Lends l;
            l.gives = l.unread = true;
            l.fits = 1;
            l.stopAt = 2;
            l.inside = [&]{ std::this_thread::sleep_for(std::chrono::milliseconds(l.asked == 1 ? 60 : 4)); };
            const Did a = reads(&l, "borrow:2,sayslend:1,partmost:16", f, k, false, s, 20*MiB);
            const double pause = a.number("pause ");
            check(a.ok && l.asked == 4 && l.back_ == 2 && a.has(", booked nothing") && pause >= 50*4 && pause < 50*50, "booked, a read lent memory for two of its parts and refused the third: "+l.did+", a pause of "+std::to_string(pause)+": "+a.err+a.line);
        }
        for(const bool others : {false, true}){
            ((void(*)())fn("fake_reset"))();
            cuCtxSetCurrent(ctx);
            void* s = nullptr;
            cuStreamCreate(&s, 1);
            fake_free(4096*MiB);
            if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "booked: no memory"); return; }
            // (the pinned buffer made, without which a read asks nobody)
            warm(s);
            Lends l;
            l.unread = true;
            l.fits = 1;
            l.inside = [&]{ std::this_thread::sleep_for(std::chrono::milliseconds(l.asked % 2 ? 40 : 4)); l.reason = others ? S::OthersRun : S::NoRoom; };
            const char* const hooks = "borrow:2,sayslend:1,partmost:16";
            const Did a = reads(&l, hooks, f, k, false, s, 20*MiB);
            usleep((useconds_t)(1000*a.number("pause ") + 5000));
            l.did.clear();
            const Did b = reads(&l, hooks, f, k, false, s, 20*MiB);
            const double more = b.number("lost ") - a.number("lost "), both = b.number("booked question "), pause = b.number("pause ");
            const std::string did = l.did;
            const int asked = l.asked;
            usleep(1000000);
            const Did c = reads(&l, hooks, f, k, false, s, 20*MiB);
            check(a.ok && b.ok && c.ok && l.asked == asked && c.has("lending: a pause |") && did == "lend lend" && b.has(", booked question ") && b.line.find("question ", b.line.find(", booked question ") + 11) == std::string::npos && both >= 44 && both < 80 && std::fabs(more - both) < 0.01 && (others || pause >= 50*44),
                  std::string("booked, a read that asks for its first part once more")+(others ? ", other threads run" : "")+": "+did+", "+std::to_string(more)+" ms more lost, a pause of "+std::to_string(pause)+", a second later "+std::to_string(l.asked - asked)+" questions: "+b.err+b.line+c.line);
        }
        unlink(f[0].c_str());
    }
}
// Refusals that no pause follows, or few: what bounds the time of the questions is the account. 1,000 reads told as 15 ms, 12 ms a question
static void byTurns(){
    const std::vector<Kind> k{{16, 0, 1, false, 0, 4}};
    const std::vector<std::string> f{make(k[0], 997)};
    const char* const what[] = {"Unread always", "Unread and other threads by turns", "a loan and other threads by turns"};
    // (questions of 12 ms, and of 3 ms: less than such a read can win by the constants, or it would ask nobody any more whatever is booked, see questionUs)
    for(const int ms : {12, 3}) for(int w = 0; w < 3; w++){
        ((void(*)())fn("fake_reset"))();
        cuCtxSetCurrent(ctx);
        void* s = nullptr;
        cuStreamCreate(&s, 1);
        fake_free(4096*MiB);
        if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "byturns: no memory"); return; }
        warm(s);
        int n = 0, lent = 0, wrong = 0;
        double asking = 0;
        std::string last;
        std::map<std::string, int> whys;
        for(int i = 0; i < 1000; i++){
            Lends l;
            l.ms = ms;
            const int turn = n;
            l.gives = w == 2 && turn % 2 == 0;
            const bool unread = w == 0 || (w == 1 && turn % 2 == 0);
            l.inside = [&]{ if(!l.gives) l.reason = unread ? S::Unread : S::OthersRun; };
            const Did d = reads(&l, "borrow:2,fixzero:15,fixlent:5", f, k, false, s, 2*MiB);
            wrong += !d.ok;
            if(!l.asked){ const size_t x = d.line.find("offers "), y = d.line.find(", zero", x); whys[x < y && y != std::string::npos ? d.line.substr(x, y - x) : d.line.substr(0, 60)]++; continue; }
            n++;
            last = d.line;
            if(l.state == (uint64_t)S::Used) lent++; else asking += d.number("question ");
        }
        check(!wrong && n > 0 && (w < 2 || lent > 0) && asking <= 0.03*15*1000 + 20, std::string("byturns, ")+what[w]+", "+std::to_string(ms)+" ms a question: "+std::to_string(n)+" of 1000 reads asked (the others: "+[&]{ std::string t; for(const auto &w : whys) t += std::to_string(w.second)+" "+w.first+"; "; return t; }()+"), "+std::to_string(lent)+" were lent to, the others' questions took "+std::to_string(asking)+" ms, "+std::to_string(wrong)+" wrong; "+last);
    }
    unlink(f[0].c_str());
}
// A program whose questions take longer than its reads can win, as from an allocator with many idle pieces, and later not: its reads soon ask only once in a while, and once the questions are short they borrow again
static void little(){
    const std::vector<Kind> k{{16, 0, 1, false, 0, 4}};
    const std::vector<std::string> f{make(k[0], 988)};
    ((void(*)())fn("fake_reset"))();
    cuCtxSetCurrent(ctx);
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    fake_free(4096*MiB);
    if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "little: no memory"); return; }
    warm(s);
    // (the forecast is made to say yes, so that only what a question takes against what can be won, by the constants between 3 and 12 ms here, decides whether a read asks)
    const char* const hooks = "borrow:2,sayslend:1";
    const double longMs = 12;
    // (What each read has to do goes by what the library says that the last question cost and by when it was asked, not by how fast the reads go, so that a busy machine changes nothing:
    // 50 times that cost, a minute at most, it counts, at most twice the one before it. A read within that time asks nobody where it counts for 12 ms or more, one that begins after it, or
    // where it counts for 3 ms at most, asks; what lies between, about one read's time, is not judged)
    double counts = 0.5, endsFrom = 0, endsTo = 0, costs = 0;
    int number = 0, wrong = 0, asked = 0, within = 0, over = 0, brief = 0, unjudged = 0;
    bool any = false;
    std::string which, unlike;
    const auto start = Clock::now();
    const auto one = [&](const double ms){
        Lends l;
        l.ms = ms;
        l.gives = true;
        const double from = since(start);
        const Did d = reads(&l, hooks, f, k, false, s, 2*MiB);
        const double to = since(start);
        const bool got = l.asked > 0;
        wrong += !d.ok;
        const bool no = any && to < endsFrom && counts >= 12, late = any && from > endsTo, yes = late || (any ? counts <= 3 : number >= 12);
        within += no;
        over += any && got && !no && counts >= 12;
        brief += any && yes && counts <= 3;
        unjudged += !no && !yes;
        if((no && got) || (yes && !got)) if(unlike.size() < 1000) unlike += "\n     read "+std::to_string(number)+(got ? " asks" : " does not ask")+", from "+std::to_string(from)+" to "+std::to_string(to)+" ms, the last question counts for "+std::to_string(counts)+" ms until "+std::to_string(endsTo)+": "+d.line;
        if(got){
            const double cost = d.number("asking cost ");
            any = true;
            asked++;
            costs += cost;
            counts = std::min(2*counts, cost);
            // (0.1 ms for what the line rounds)
            endsFrom = from + std::min(60000.0, 50*cost) - 0.1;
            endsTo = to + std::min(60000.0, 50*cost) + 0.1;
            if(asked < 20) which += " "+std::to_string(number);
        }
        number++;
    };
    const auto judge = [&](const std::string &what, const bool enough){
        const std::string did = std::to_string(number)+" reads, asked by"+which+(asked >= 20 ? " and more" : "")+"; "+std::to_string(within)+" judged while the last question counted, "+std::to_string(over)+" that asked once it no longer did, "+std::to_string(brief)+" after a short one, "+std::to_string(unjudged)+" not judged, "+std::to_string(wrong)+" wrong";
        check(!wrong && unlike.empty() && enough, "little, "+what+": "+(unlike.empty() && !wrong && !enough ? "COULD NOT JUDGE, too few reads told anything: " : "")+did+unlike);
    };
    for(int i = 0; i < 3000 && unlike.size() < 1000 && (i < 400 || over < 2); i++) one(longMs);
    judge("questions of 12 ms, "+std::to_string(costs)+" ms of "+std::to_string(since(start)), within >= 100 && over >= 2);
    number = asked = within = over = brief = unjudged = 0;
    which.clear();
    // (on a busy machine many of these take some ms too, and count: so all that had to ask are counted, for two minutes at most, among them three after a short question)
    const auto enough = [&]{ return over >= 1 && brief >= 3 && over + brief >= 40; };
    for(const auto from = Clock::now(); since(from) < 120000 && unlike.size() < 1000 && !enough();) one(0);
    judge("questions that take none", enough());
    unlink(f[0].c_str());
}
// What a read in a lent block is told to take is its plan's time, with no price of the block's own beside it. The stand-in's card is no measured one, and the nearest one's 2.898 ms would be in it.
// A context's first read is told by the constants alone, beside what passed before its question, so it is told the same every time
static void price(){
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{make(k[0], 989)};
    const double want = 6.096;
    double lent[2] = {-1, -1};
    std::string line;
    for(double &x : lent){
        ((void(*)())fn("fake_reset"))();
        cuCtxSetCurrent(ctx);
        void* s = nullptr;
        cuStreamCreate(&s, 1);
        fake_free(4096*MiB);
        if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "price: no memory"); return; }
        warm(s);
        Lends l;
        const Did d = reads(&l, "borrow:2", f, k, false, s, 20*MiB);
        line = d.line;
        if(d.ok && d.has("the first read")) x = d.number(", lent ") - d.number(", before ");
    }
    check(std::fabs(lent[0] - want) < 0.3 && std::fabs(lent[1] - want) < 0.3, "price: two contexts' first reads are told to take "+std::to_string(lent[0])+" and "+std::to_string(lent[1])+" ms in a block, after what passed before the question, "+std::to_string(want)+" expected; "+line);
    unlink(f[0].c_str());
}
// Loans that waited for their storage much longer than the reads as with 0 that did: none is lent to for a while, and then again, as the reads told as with 0 make up for it
static void stalled(){
    const std::vector<Kind> k{{16, 0, 1, false, 0, 4}};
    const std::vector<std::string> f{make(k[0], 998)};
    ((void(*)())fn("fake_reset"))();
    cuCtxSetCurrent(ctx);
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    fake_free(4096*MiB);
    if(cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ check(false, "stalled: no memory"); return; }
    warm(s);
    int wrong = 0, loans = 0, held = 0, until = 0;
    std::string why;
    // (known well enough first that it borrows)
    for(int i = 0, used = 0; i < 400 && used < 3; i++){ Lends l; l.gives = true; wrong += !reads(&l, "borrow:2,fixzero:15,fixlent:5", f, k, false, s, 2*MiB).ok; used += l.state == (uint64_t)S::Used; }
    for(int i = 0; i < 400 && !why.size(); i++){
        Lends l;
        l.gives = true;
        // (told to have taken 400 ms, the reads as with 0 that wait 15)
        const Did d = reads(&l, "borrow:2,fixzero:15,fixlent:400,readin:0", f, k, false, s, 2*MiB);
        wrong += !d.ok;
        loans += l.state == (uint64_t)S::Used;
        if(d.has("not faster where it waits")) why = d.line;
    }
    for(int i = 0; i < 1000 && !until; i++){
        Lends l;
        l.gives = true;
        const Did d = reads(&l, "borrow:2,fixzero:15,fixlent:5", f, k, false, s, 2*MiB);
        wrong += !d.ok;
        if(l.state == (uint64_t)S::Used) until = i + 1; else held++;
    }
    check(!wrong && why.size() && loans > 0 && until > 1, "stalled: "+std::to_string(loans)+" loans held up, "+std::to_string(held)+" reads after them as with 0, the first loan at read "+std::to_string(until)+" (0: none in 1000), "+std::to_string(wrong)+" wrong; "+why);
    unlink(f[0].c_str());
}
// Over the free memory in steps of half a MiB, from none to more than a read needs: the way and the parts told of a read's own way are those it runs, and those of
// the read with CPPTIFF_GPU_LEND=0. With CPPTIFF_GPU_STRICT=1 a read that fails without a loan has asked for one, and works with it
static void band(){
    warm();
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    const uint64_t pages = 16, bytes = pages*X*Y*2;
    const Ptr at = out;
    int number = 0;
    for(const int codec : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE, COMPRESSION_LZW}) for(const uint32_t rows : {16u, 512u}){
        const std::string f = folder+"/ask_band"+std::to_string(getpid())+"_"+std::to_string(number++)+".tif";
        TIFF* const t = TIFFOpen(f.c_str(), "w");
        for(uint64_t z = 0; z < pages; z++){
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_COMPRESSION, codec); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, rows);
            for(uint32_t q = 0; q < Y/rows; q++) TIFFWriteEncodedStrip(t, q, values.data() + (z*Y + q*rows)*X, (tmsize_t)(rows*X*2));
            TIFFWriteDirectory(t);
        }
        TIFFClose(t);
        struct Saw { bool ok; std::string way, parts, err, line; };
        const auto once = [&](S::Lender* const l, const uint64_t freeB){
            gpuReleaseTiffBuffers();
            fake_free(freeB);
            // (countcold: for both, or a look at the file that a busy machine held up has one of them planned by the size nvCOMP names, as a cold file's is)
            setenv("CPPTIFF_GPU_TEST_FAIL", l ? "lendsays:0,countcold:1,waits:0,borrow:1,sayslend:1" : "countcold:1", 1);
            std::memset((void*)(uintptr_t)at, 0, bytes);
            said();
            S s;
            s.lender = l;
            Saw x;
            x.ok = !gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)at}}, false, nullptr, 2, x.err, l ? &s : nullptr);
            cuStreamSynchronize(nullptr);
            if(x.ok && std::memcmp((const void*)(uintptr_t)at, values.data(), bytes)) x.err = "WRONG VALUES";
            x.line = said();
            const size_t n = x.line.find("batches: ");
            x.parts = n == std::string::npos ? "none" : x.line.substr(n + 9, x.line.find(',', n) - n - 9);
            x.way = x.line.find("strips decoded on the host") != std::string::npos ? "CPU" : "GPU";
            return x;
        };
        // (with room: nvCOMP started for this codec)
        check(once(nullptr, 4096*MiB).err.empty(), "band: a read with room");
        for(const bool strict : {false, true}){
            setenv("CPPTIFF_GPU_STRICT", strict ? "1" : "0", 1);
            int cells = 0, bad = 0, asked = 0, failed = 0, roomy = 0;
            std::map<std::string, int> ways;
            std::string why;
            for(uint64_t half = 0; half <= 400 && roomy < 8; half++){
                const uint64_t freeB = half*(MiB/2);
                Lends l;
                const Saw zero = once(nullptr, freeB), d = once(&l, freeB);
                std::string w;
                Did line;
                line.line = d.line;
                const double plan = line.number("own parts "), ran = std::atof(d.line.c_str() + std::min(d.line.size(), d.line.find("/", d.line.find("own parts ")) + 1));
                const bool toldCpu = line.has("by the CPU/"), ranCpu = line.has("/CPU, state");
                if(zero.ok != d.ok || (zero.ok && (zero.way != d.way || zero.parts != d.parts)) || zero.err == "WRONG VALUES" || d.err == "WRONG VALUES") w = "otherwise than with 0 ("+zero.way+" "+zero.parts+" "+zero.err+"), "+d.way+" "+d.parts+" "+d.err;
                if(d.ok && plan > 0 && (plan != ran || toldCpu != ranCpu)) w += " told "+std::to_string((int)plan)+(toldCpu ? " CPU" : " GPU")+", ran "+std::to_string((int)ran)+(ranCpu ? " CPU" : " GPU");
                if(strict && !zero.ok){
                    failed++;
                    Lends g;
                    g.gives = true;
                    const Saw e = once(&g, freeB);
                    if(!l.asked || !g.asked || !e.ok || !e.err.empty()) w += " fails, asked "+std::to_string(l.asked)+" and "+std::to_string(g.asked)+", with a block: "+(e.ok ? "right " : "fails ")+e.err+" "+told(g);
                }
                asked += l.asked > 0;
                roomy = zero.ok && !l.asked && zero.way == "GPU" && zero.parts == "1" ? roomy + 1 : 0;
                ways[zero.ok ? zero.way+" "+zero.parts : "fails"]++;
                cells++;
                if(!w.empty() && ++bad <= 10) why += "\n     "+std::to_string(half/2)+(half % 2 ? ".5" : "")+" MiB free: "+w+"; "+d.line.substr(0, 700)+"\n     with 0: "+zero.line.substr(0, 1200);
            }
            std::string all;
            for(auto &x : ways) all += ", "+std::to_string(x.second)+" x "+x.first;
            check(!bad && roomy == 8 && asked > 10 && (strict ? failed > 2 && ways.size() > 2 : !failed && ways.size() > 1), std::string("band, ")+(codec == COMPRESSION_ZSTD ? "zstd" : codec == COMPRESSION_LZW ? "LZW" : "deflate")+", strips of "+std::to_string(rows*2)+" KiB"+(strict ? ", strict: " : ": ")+
                  std::to_string(cells)+" amounts, "+std::to_string(bad)+" wrong, "+std::to_string(asked)+" asked"+all+why);
        }
        unlink(f.c_str());
    }
    setenv("CPPTIFF_GPU_STRICT", "0", 1);
}
// (free memory in steps of a page around what nvCOMP's start needs beside a read's buffers: a read whose lender has nothing goes as with 0, by the same way, in
// the same parts, with the same buffers kept and the start made or not, and so does the read after it. nvCOMP not started, its start's memory taken by the
// module that the library loads for that (the sign 1) or not (0), and started. CPPTIFF_GPU_LEND=1, whose reads are several calls of the wrapper's: gpu_ask.py)
static void narrow(){
    const auto fake_reset = (void(*)())fn("fake_reset");
    const auto fake_moduletakes = (void(*)(size_t))fn("fake_moduletakes");
    const auto fake_start = (void(*)(size_t))nv("fake_start");
    const auto fake_started = (int(*)())nv("fake_started");
    const auto fake_decodes = (long(*)())nv("fake_decodes");
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    const uint64_t pages = 16, bytes = pages*X*Y*2;
    for(const int codec : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE}) for(const int state : {0, 1, 2}){
        const std::string f = folder+"/ask_narrow"+std::to_string(getpid())+".tif";
        TIFF* const t = TIFFOpen(f.c_str(), "w");
        for(uint64_t z = 0; z < pages; z++){
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_COMPRESSION, codec); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 16);
            for(uint32_t q = 0; q < Y/16; q++) TIFFWriteEncodedStrip(t, q, values.data() + (z*Y + q*16)*X, (tmsize_t)(16*X*2));
            TIFFWriteDirectory(t);
        }
        TIFFClose(t);
        std::string why;
        int differ = 0, cells = 0, wrong = 0, asked = 0, unasked = 0, differTold = 0, words = 0;
        std::string whyTold;
        std::map<std::string, int> ways;
        for(uint64_t freeB = state == 2 ? 2 : 10; freeB <= (state == 2 ? 100u : 190u); freeB += 2){
            std::string saw[3];
            for(int arm = 0; arm < 3; arm++){    // (0; as the forecast says, which says yes; one whose allocators may hold memory, made again as with 0 where it is told to give that back)
                fake_reset();
                cuCtxSetCurrent(ctx);
                fake_start((state == 1 ? 2 : 40)*MiB);
                fake_moduletakes(state == 1 ? 40*MiB : 0);
                fake_free(4096*MiB);
                Ptr at = 0;
                if(cuMemAlloc_v2(&at, bytes)){ check(false, "narrow: no memory"); return; }
                const auto once = [&](S::Lender* const l, const char* const hooks){
                    setenv("CPPTIFF_GPU_TEST_FAIL", (std::string("lendsays:0,countcold:1,waits:0")+hooks).c_str(), 1);
                    std::memset((void*)(uintptr_t)at, 0, bytes);
                    fake_decodes();
                    said();
                    S s;
                    s.lender = l;
                    if(arm == 2){ s.keep = true; s.nothingCached = false; s.tellsGivenBack = 1; }
                    std::string err;
                    uint8_t bad = gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)at}}, false, nullptr, 2, err, l || arm == 2 ? &s : nullptr);
                    if(bad && arm == 2 && err.find("for nvCOMP's start on this GPU") != std::string::npos){
                        words++;
                        said();
                        bad = gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)at}}, false, nullptr, 2, err, nullptr);
                    }
                    cuStreamSynchronize(nullptr);
                    const std::string line = said();
                    const size_t n = line.find("batches: ");
                    wrong += bad || std::memcmp((const void*)(uintptr_t)at, values.data(), bytes);
                    return std::to_string(fake_decodes())+" by nvCOMP, "+(n == std::string::npos ? "no line" : line.substr(n, line.find(',', n) - n))+", "+std::to_string((fake_used() - bytes) >> 10)+" KiB, "+
                           std::to_string(fake_pinnedheld() >> 10)+" pinned, "+(fake_started() ? "started" : "not started")+"; ";
                };
                if(state == 2){ once(nullptr, ""); gpuReleaseTiffBuffers(); }
                fake_free(freeB*MiB);
                for(int k = 0; k < 2; k++){
                    Lends l;
                    saw[arm] += once(arm == 1 ? &l : nullptr, arm == 1 ? ",borrow:2,sayslend:1" : "");
                    if(arm == 1 && !k) (l.asked ? asked : unasked)++;
                }
            }
            cells++;
            ways[saw[0]]++;
            if(saw[2] != saw[0] && ++differTold <= 6) whyTold += "\n     "+std::to_string(freeB)+" MiB free, 0: "+saw[0]+" told: "+saw[2];
            if(saw[1] != saw[0] && ++differ <= 12) why += "\n     "+std::to_string(freeB)+" MiB free, 0: "+saw[0]+" forecast: "+saw[1];
        }
        fake_start(0);
        fake_moduletakes(0);
        unlink(f.c_str());
        std::string all;
        for(auto &x : ways) all += "\n     "+std::to_string(x.second)+" x "+x.first;
        // (asked: only of zstd, and once nvCOMP has started)
        // (told to give memory back only where nvCOMP has not started and its start does not fit)
        const std::string which = std::string("narrow, ")+(codec == COMPRESSION_ZSTD ? "zstd" : "deflate")+(state == 2 ? ", nvCOMP started" : state ? ", its start's memory taken by the module" : ", nvCOMP not started");
        check(!differTold && !wrong && (words > 0) == (state != 2), which+": a caller whose allocators may hold memory, "+std::to_string(cells)+" amounts: "+std::to_string(differTold)+" otherwise than with 0, "+std::to_string(words)+" told to give memory back;"+whyTold);
        check(!differ && !wrong && (asked > 0) == (state == 2 && codec == COMPRESSION_ZSTD) && ways.size() > 2, std::string("narrow, ")+(codec == COMPRESSION_ZSTD ? "zstd" : "deflate")+(state == 2 ? ", nvCOMP started: " : state ? ", the start's memory taken: " : ", not taken: ")+std::to_string(cells)+" amounts, "+
              std::to_string(differ)+" otherwise than with 0, "+std::to_string(wrong)+" wrong, "+std::to_string(asked)+" first reads asked, "+std::to_string(unasked)+" did not;"+why+(differ ? "" : all));
    }
}
// (nvCOMP not started, the memory of its start taken after the library has looked: what a caller is told whose allocators may hold memory)
static void startFits_(){
    const auto fake_reset = (void(*)())fn("fake_reset");
    const auto fake_moduletakes = (void(*)(size_t))fn("fake_moduletakes");
    const auto fake_start = (void(*)(size_t))nv("fake_start");
    const auto fake_started = (int(*)())nv("fake_started");
    const std::string f = make(Kind{16, 0, 1, false, 0, 16}, 992);
    const uint64_t bytes = 16*X*Y*2;
    Ptr at = 0;
    const auto anew = [&](const size_t start, const size_t takes, const uint64_t freeB){
        fake_reset();
        cuCtxSetCurrent(ctx);
        fake_start(start);
        fake_moduletakes(takes);
        fake_free(4096*MiB);
        cuMemAlloc_v2(&at, bytes);
        fake_free(freeB);
        setenv("CPPTIFF_GPU_TEST_FAIL", "countcold:1", 1);
    };
    const auto one = [&](const bool keep, std::string &err){
        S s;
        s.keep = keep; s.nothingCached = false; s.tellsGivenBack = 1;
        const uint8_t bad = gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)at}}, false, nullptr, 2, err, &s);
        cuStreamSynchronize(nullptr);
        return !bad;
    };
    const auto asks = [](const std::string &e){ return e.find("for nvCOMP's start on this GPU") != std::string::npos; };
    std::string e[4];
    // (refused after the look: by the CPU, nobody told; once that second is over the next read is told, and with memory given back the one after it starts nvCOMP)
    anew(2*MiB, 40*MiB, 100*MiB);
    const bool first = one(true, e[0]);
    const int then = fake_started();
    fake_free(12*MiB);
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    const bool second = one(true, e[1]);
    fake_moduletakes(0);
    fake_free(1500*MiB);
    const bool third = one(true, e[2]);
    check(first && !then && !second && asks(e[1]) && third && fake_started(), "startfits: a start refused after the look: the read works ("+std::to_string(first)+"), nvCOMP started "+std::to_string(then)+", the next is told to give memory back: "+e[1]+"; with memory: "+std::to_string(third)+", started "+std::to_string(fake_started()));
    // (strict: told what to give back and to call again, not failed for good)
    setenv("CPPTIFF_GPU_STRICT", "1", 1);
    anew(2*MiB, 40*MiB, 100*MiB);
    const bool strict = one(true, e[0]);
    check(!strict && e[0].find("Not enough GPU memory for this read") != std::string::npos && asks(e[0]), "startfits: the same with CPPTIFF_GPU_STRICT=1, told: "+std::to_string(strict)+" "+e[0]);
    setenv("CPPTIFF_GPU_STRICT", "0", 1);
    // (keep false: room for the start, not for the buffers beside it: the sized error, whose caller lends them)
    anew(40*MiB, 0, 100*MiB);
    const bool lends = one(false, e[0]);
    check(!lends && e[0].find("Not enough GPU memory for this read") != std::string::npos, "startfits: a caller that may lend the buffers beside the start is told their size: "+std::to_string(lends)+" "+e[0]);
    // (a read that goes over to the CPU is told to need what it takes there, the strips' size and a little, not the parts for nvCOMP as well (68 MiB together):
    // where the start doesn't fit, and where the start is lost to another call after the read was planned)
    const auto told = [&](const uint64_t freeB, const char* hook){
        anew(2*MiB, 0, freeB);
        setenv("CPPTIFF_GPU_TEST_FAIL", hook, 1);
        S s;
        s.keep = true; s.nothingCached = true;
        std::string err;
        const uint8_t bad = gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)at}}, false, nullptr, 2, err, &s);
        cuStreamSynchronize(nullptr);
        return bad ? (uint64_t)0 : (uint64_t)s.needed;
    };
    const uint64_t noRoom = told(48*MiB, "countcold:1"), lost = told(124*MiB, "countcold:1,startlost:0");
    check(noRoom >= bytes && noRoom <= bytes + MiB, "startfits: what a read by the CPU is told to need, no room for the start: "+std::to_string(noRoom)+" bytes for "+std::to_string(bytes));
    check(lost >= bytes && lost <= bytes + MiB, "startfits: the same, the start lost after the plan: "+std::to_string(lost)+" bytes for "+std::to_string(bytes));
    fake_start(0);
    fake_moduletakes(0);
    unlink(f.c_str());
}
// What a read that is given a scratch and no block tells its caller, which chooses the next read's block by it: beside a read with no scratch in the same state, whose way it goes
static void needs(){
    const auto fake_reset = (void(*)())fn("fake_reset");
    const auto fake_queries = (long(*)())fn("fake_queries");
    const auto fake_used = (uint64_t(*)())fn("fake_used");
    const auto fake_start = (void(*)(size_t))nv("fake_start");
    const auto fake_decodes = (long(*)())nv("fake_decodes");
    const auto fake_names = (void(*)(double))nv("fake_names");
    // (nvCOMP not started, over the amounts of free memory: by the CPU it says startShort and what that way takes, by the GPU neither)
    {
        const Kind k{16, 0, 1, false, 0, 16};
        const std::string f = make(k, 993);
        const uint64_t bytes = 16*X*Y*2;
        // (limited: CPPTIFF_GPU_PART_MAX_MB set, with which a read asks for the free memory only once its buffers found no room)
        for(const bool limited : {false, true}) for(const bool keep : {false, true}){
            if(limited) setenv("CPPTIFF_GPU_PART_MAX_MB", "64", 1);
            std::string off;
            int host = 0, gpu = 0;
            for(uint64_t freeB = 8; freeB <= 200; freeB += 8){
                struct One { bool ok = false; long decodes = 0, looks = 0; uint64_t needed = 0; bool startShort = false; std::string err; uint64_t used = 0; } r[4];
                // (0: no scratch; 1 to 3: with one, the first and the two after it)
                Clock::time_point from;
                for(int i = 0; i < 4; i++){
                    static Ptr at = 0;
                    if(i == 2) from = Clock::now();
                    if(i < 2){
                        fake_reset();
                        cuCtxSetCurrent(ctx);
                        fake_start(2*MiB);
                        fake_free(4096*MiB);
                        cuMemAlloc_v2(&at, bytes);
                        fake_free(freeB*MiB);
                        setenv("CPPTIFF_GPU_TEST_FAIL", "countcold:1", 1);
                    }
                    std::memset((void*)(uintptr_t)at, 0, bytes);
                    r[i].used = fake_used();
                    fake_queries();
                    fake_decodes();
                    S s;
                    s.keep = keep; s.nothingCached = true;
                    r[i].ok = !gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)at}}, false, nullptr, 2, r[i].err, i ? &s : nullptr);
                    cuStreamSynchronize(nullptr);
                    r[i].ok = r[i].ok && holds(at, k, false);
                    r[i].decodes = fake_decodes(); r[i].looks = fake_queries(); r[i].needed = s.needed; r[i].startShort = s.startShort;
                }
                const bool within = since(from) < 900;
                const auto told = [&](const One &x){ return x.decodes ? !x.startShort && x.needed > 2*bytes : x.startShort && x.needed >= bytes && x.needed <= bytes + MiB; };
                (r[1].decodes ? gpu : host)++;
                std::string why;
                for(int i = 0; i < 4; i++) if(!r[i].ok) why += " read "+std::to_string(i)+" failed or is wrong: "+r[i].err+";";
                if(!r[0].decodes != !r[1].decodes) why += " not the way of a read with no scratch;";
                if(r[1].looks > r[0].looks) why += " "+std::to_string(r[1].looks)+" looks at the free memory, "+std::to_string(r[0].looks)+" with no scratch;";
                for(int i = 1; i < 4; i++) if(!told(r[i])) why += " read "+std::to_string(i)+(r[i].decodes ? " by the GPU" : " by the CPU")+": startShort "+std::to_string(r[i].startShort)+", needed "+std::to_string(r[i].needed)+";";
                // (in the second after a start with no room the reads look no more, but for the second's one look, or that and as many as with no scratch where the first left buffers)
                if(!r[1].decodes && within && (!r[2].looks || r[2].looks > (r[2].used == r[1].used ? 1 : r[0].looks + 1))) why += " the second looks "+std::to_string(r[2].looks)+" times, with no scratch "+std::to_string(r[0].looks)+", "+std::to_string(r[1].used)+" bytes in use before the first, "+std::to_string(r[2].used)+" before it;";
                if(!r[1].decodes && r[3].looks && within) why += " the third looks "+std::to_string(r[3].looks)+" times;";
                if(!why.empty()) off += " | "+std::to_string(freeB)+" MiB free:"+why;
            }
            check(off.empty() && host > 3 && gpu > 3, "needs, keep "+std::to_string(keep)+(limited ? ", its parts limited" : "")+", nvCOMP not started: "+std::to_string(host)+" amounts by the CPU, "+std::to_string(gpu)+" by the GPU"+off);
            unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        }
        unlink(f.c_str());
        fake_reset();
        cuCtxSetCurrent(ctx);
        fake_start(0);
        fake_free(4096*MiB);
        cuMemAlloc_v2(&out, Z*MiB);
        cuMemAlloc_v2(&block, blockBytes);
    }
    const auto fake_refuse = (void(*)(long, long))fn("fake_refuse");
    // (memory that comes free in the second in which such reads do not look: a caller that did not say nothingCached looks at each read, and uses it at once; one that did
    // within that second)
    {
        const Kind k{16, 0, 1, false, 0, 16};
        const std::string f = make(k, 990);
        for(const bool says : {false, true}){
            fake_reset();
            cuCtxSetCurrent(ctx);
            fake_start(40*MiB);
            fake_free(4096*MiB);
            cuMemAlloc_v2(&out, 16*MiB);
            const auto one = [&](const uint64_t freeB){
                S s;
                s.keep = true; s.nothingCached = says;
                fake_decodes();
                Did d = reads(nullptr, "", {f}, {k}, false, nullptr, freeB, &s);
                // (asked to give memory back: made once more)
                if(!d.ok && !says) d = reads(nullptr, "", {f}, {k}, false, nullptr, freeB);
                if(!d.ok) check(false, "needs, memory come free: "+d.err);
                return fake_decodes() > 0;
            };
            bool before = false;
            for(int i = 0; i < 3; i++) before = one(24*MiB) || before;
            const auto t = Clock::now();
            const bool first = one(3000*MiB);
            bool then = first;
            while(!then && since(t) < 3000){ std::this_thread::sleep_for(std::chrono::milliseconds(20)); then = one(3000*MiB); }
            const double ms = since(t);
            check(!before && then && (says ? ms < 1500 : first), std::string("needs, memory come free, ")+(says ? "nothing cached said" : "nothing said")+": the GPU "+(first ? "at once" : then ? "within the second" : "NOT")+(before ? ", and BEFORE" : ""));
            fake_start(2*MiB);
        }
        // (and that a read of another size used first, which started nvCOMP: at once, whatever is said)
        const Kind more{16, 0, 1, false, 0, 12};
        const std::string g = make(more, 987);
        fake_reset();
        cuCtxSetCurrent(ctx);
        fake_start(40*MiB);
        fake_free(4096*MiB);
        cuMemAlloc_v2(&out, 16*MiB);
        std::string did, why;
        const auto one = [&](const std::string &file, const Kind &kind, const uint64_t freeB){
            S s;
            s.keep = s.nothingCached = true;
            fake_decodes();
            const Did d = reads(nullptr, "", {file}, {kind}, false, nullptr, freeB, &s);
            did += !d.ok ? " failed" : fake_decodes() ? " GPU" : " CPU";
            why += d.err;
        };
        for(int i = 0; i < 3; i++) one(f, k, 24*MiB);
        one(g, more, 3000*MiB);
        one(f, k, 3000*MiB);
        check(did == " CPU CPU CPU GPU GPU", "needs, memory come free, nvCOMP started by a read of another size:"+did+why);
        fake_start(2*MiB);
        unlink(g.c_str());
        unlink(f.c_str());
    }
    // (nothing said of the caller's allocators: a read worth nvCOMP's start is asked for the give-back once. In the second after it, one not worth the start looks no more once the
    // slots have their buffers, one worth it once. 128 strips: worth it with 1 thread, not with 2)
    for(const bool limited : {false, true}){
        if(limited) setenv("CPPTIFF_GPU_PART_MAX_MB", "1024", 1);
        const Kind k{16, 0, 1, false, 0, 4};
        const std::string f = make(k, 988);
        fake_reset();
        cuCtxSetCurrent(ctx);
        fake_start(60*MiB);
        fake_free(4096*MiB);
        cuMemAlloc_v2(&out, 4*MiB);
        fake_free(40*MiB);
        std::string did;
        long looks[6];
        for(int i = 0; i < 6; i++){
            std::memset((void*)(uintptr_t)out, 0, 4*MiB);
            S s;
            s.keep = true;
            std::string err;
            fake_queries();
            fake_decodes();
            const bool bad = gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)out}}, false, nullptr, i > 1 && i < 5 ? 2 : 1, err, &s);
            cuStreamSynchronize(nullptr);
            looks[i] = fake_queries();
            did += bad ? " asked" : fake_decodes() ? " GPU" : !holds(out, k, false) ? " WRONG" : s.startShort ? " CPU" : " CPU, start not said to be short";
        }
        std::string n;
        for(const long x : looks) n += " "+std::to_string(x);
        check(did.compare(0, 10, " asked CPU") == 0 && did.find("GPU") == std::string::npos && did.find("WRONG") == std::string::npos && looks[4] == 0 && looks[5] == 1,
              std::string("needs, asked for the give-back")+(limited ? ", its parts limited" : "")+", with 1, 1, 2, 2, 2 and 1 threads:"+did+"; looks at the free memory:"+n);
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        fake_start(2*MiB);
        unlink(f.c_str());
    }
    // (a read of two parts with room for one bigger one, which takes less than the two side by side: a block of what it is told holds the parts of a read in it)
    {
        const Kind k{16, 0, 1, false, 0, 64};
        const std::string f = make(k, 992);
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        for(const bool started : {false, true}) for(const bool keep : {false, true}){
            int one = 0;
            std::string off;
            for(uint64_t freeB = 280; freeB <= 520; freeB += 20){
                fake_reset();
                cuCtxSetCurrent(ctx);
                fake_start(40*MiB);
                fake_free(4096*MiB);
                Ptr block = 0;
                cuMemAlloc_v2(&out, 64*MiB);
                cuMemAlloc_v2(&block, 512*MiB);
                if(started){ reads(nullptr, "", {f}, {k}, false, nullptr, 2048*MiB); gpuReleaseTiffBuffers(); }
                S none;
                none.keep = keep; none.nothingCached = true;
                const Did a = reads(nullptr, "", {f}, {k}, false, nullptr, freeB*MiB, &none);
                gpuReleaseTiffBuffers();
                S in;
                in.base = (void*)(uintptr_t)block; in.bytes = none.needed; in.nothingCached = true;
                const Did b = reads(nullptr, "", {f}, {k}, false, nullptr, freeB*MiB, &in);
                one += a.ok && a.has("1 reads in 1 parts") && b.has("1 reads in 2 parts");
                if(!a.ok || !b.ok || !none.needed || none.needed > 512*MiB || !b.has("made its own 0 MiB") || in.needed > in.bytes)
                    off += " | "+std::to_string(freeB)+" MiB free: told "+std::to_string(none.needed)+", in such a block: used "+std::to_string(in.used)+", needed "+std::to_string(in.needed)+" "+a.err+b.err;
            }
            check(off.empty() && one > 0, "needs, keep "+std::to_string(keep)+(started ? ", nvCOMP started" : ", nvCOMP not started")+", one part where a read in a block goes in two: "+std::to_string(one)+" amounts of free memory"+off);
        }
        unlink(f.c_str());
    }
    // (nvCOMP started by the read itself, whose first parts, of 1 MiB, find room and a later one, of a strip of 4 MiB, does not, the driver giving nothing more from
    // some buffer on: that part ends on the CPU, but not for the start, so the read is told what a block for the GPU's parts takes, and the same read in a block of just that goes in it)
    {
        std::vector<Kind> two{{16, 0, 1, false, 0, 4}, {(uint32_t)Y, 0, 4, false, 0, 2}};
        two[1].chunky = true;
        const std::vector<std::string> files{make(two[0], 992), make(two[1], 993)};
        setenv("CPPTIFF_GPU_PART_MAX_MB", "1", 1);
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        for(const bool keep : {false, true}){
            int both = 0;
            std::string off;
            for(long from = 0; from < 24; from++){
                fake_reset();
                cuCtxSetCurrent(ctx);
                fake_start(40*MiB);
                fake_free(4096*MiB);
                Ptr block = 0;
                cuMemAlloc_v2(&out, 32*MiB);
                cuMemAlloc_v2(&block, 256*MiB);
                S none;
                none.keep = keep; none.nothingCached = true;
                fake_decodes();
                fake_refuse(from, 1000);
                const Did a = reads(nullptr, "", files, two, true, nullptr, 1024*MiB, &none);
                fake_refuse(0, 0);
                const std::string at = " | refused from buffer "+std::to_string(from)+" on: ";
                if(!a.ok) off += at+a.err;
                // (part of it by nvCOMP and part by the CPU)
                if(!fake_decodes() || a.has(" 0.0 MB decoded on the host") || a.has("(0.0 MB decoded), 0.0 MB for the GPU's LZW")) continue;
                both++;
                S in;
                in.base = (void*)(uintptr_t)block; in.bytes = none.needed;
                const Did b = reads(nullptr, "", files, two, true, nullptr, 8*MiB, &in);
                if(none.startShort || !none.needed || none.needed > 256*MiB || !b.ok || !b.has(" 0.0 MB decoded on the host") || !in.used || in.used > in.bytes || in.needed > in.bytes || in.startShort)
                    off += at+"startShort "+std::to_string(none.startShort)+", told "+std::to_string(none.needed)+"; in such a block: used "+std::to_string(in.used)+", needed "+std::to_string(in.needed)+" "+b.err;
            }
            check(off.empty() && both > 0, "needs, keep "+std::to_string(keep)+", nvCOMP started by the read itself, a later part without room: "+std::to_string(both)+" places of the first refusal"+off);
        }
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        for(const std::string &f : files) unlink(f.c_str());
    }
    // (reads whose strips the kernels place: each kind short of memory, nvCOMP not started or started, then lent a block of what it was told and short as before: it runs in
    // that, and is told no more)
    {
        const std::vector<std::pair<const char*, Kind>> kinds{{"strips", {32, 0, 1, false, 0, 32}}, {"strips, a predictor", {32, 0, 1, true, 0, 32}}, {"tiles", {0, 128, 1, false, 0, 32}}, {"planes", {32, 0, 3, false, 0, 11}},
                                                             {"colour", {32, 0, 3, false, 0, 11, 0, 0, 0, 0, true}},
                                                             {"tiles of 8 bits half as wide as the image", {0, 512, 1, false, 0, 64, 0, 0, 0, 0, false, true}}};
        int number = 995;
        for(auto &x : kinds) for(const bool flip : {false, true}){
            const Kind &k = x.second;
            const std::string f = make(k, number++);
            const uint64_t bytes = k.z*(uint64_t)k.samples*X*Y*(k.eight ? 1 : 2);
            std::string off, says;
            for(const bool started : {false, true}) for(const uint64_t freeB : {24*MiB, 40*MiB, 64*MiB, 96*MiB}){
                fake_reset();
                cuCtxSetCurrent(ctx);
                fake_free(4096*MiB);
                fake_start(48*MiB);
                cuMemAlloc_v2(&out, Z*MiB);
                cuMemAlloc_v2(&block, blockBytes);
                if(started){
                    const Did w = reads(nullptr, "", {f}, {k}, flip, nullptr, 4096*MiB);
                    if(!w.ok) off += " | the first read: "+w.err;
                    gpuReleaseTiffBuffers();
                }
                S none, lent;
                none.nothingCached = lent.nothingCached = true;
                fake_decodes();
                const Did a = reads(nullptr, "", {f}, {k}, flip, nullptr, freeB, &none);
                const bool gpu = fake_decodes() > 0;
                lent.base = (void*)(uintptr_t)block;
                lent.bytes = none.needed;
                const Did b = reads(nullptr, "", {f}, {k}, flip, nullptr, freeB, &lent);
                const std::string cell = std::string(started ? "started" : "not started")+", "+std::to_string(freeB/MiB)+" MiB free, by the "+(gpu ? "GPU" : "CPU")+": "+std::to_string(none.needed >> 20)+" MiB told";
                says += (says.empty() ? "" : "; ")+cell;
                // (what the GPU's parts take is the compressed strips and nvCOMP's own beside the values, where the CPU's are the values)
                const bool right = a.ok && b.ok && none.startShort == (!started && !gpu) && (started ? none.needed > 2*bytes : gpu || none.needed <= bytes + bytes/4 + MiB) && none.needed <= blockBytes &&
                                   lent.needed <= none.needed && lent.used > 0;
                if(!right) off += " | "+cell+", startShort "+std::to_string(none.startShort)+"; a block of that: "+std::to_string(lent.needed >> 20)+" needed, "+std::to_string(lent.used >> 20)+" used; "+a.err+b.err;
            }
            check(off.empty(), std::string("needs, ")+x.first+(flip ? ", MATLAB's order" : "")+": "+(off.empty() ? says : off));
            unlink(f.c_str());
        }
        fake_reset();
        cuCtxSetCurrent(ctx);
        fake_start(0);
        fake_free(4096*MiB);
        cuMemAlloc_v2(&out, Z*MiB);
        cuMemAlloc_v2(&block, blockBytes);
    }
    // (zstd and deflate in one read, one of them started: with no block, and no room for the other's start, all of it goes to the CPU, but in a block only the other's
    // strips do, so what that takes is told: such a block holds the read, with nothing made beside it)
    for(const uint32_t rows : {(uint32_t)16, (uint32_t)512}) for(const bool deflateStarted : {false, true}){
        std::vector<Kind> two(2, Kind{rows, 0, 1, false, 0, 16});
        two[1].deflate = true;
        const std::vector<std::string> files{make(two[0], 991), make(two[1], 990)};
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        int host = 0;
        std::string off, says;
        for(const bool flip : {false, true}) for(const uint64_t freeB : {8*MiB, 24*MiB, 44*MiB, 64*MiB, 96*MiB}){
            fake_reset();
            cuCtxSetCurrent(ctx);
            fake_start(40*MiB);
            fake_free(4096*MiB);
            cuMemAlloc_v2(&out, 32*MiB);
            cuMemAlloc_v2(&block, blockBytes);
            const Did w = reads(nullptr, "", {files[deflateStarted]}, {two[deflateStarted]}, flip, nullptr, 4096*MiB);
            gpuReleaseTiffBuffers();
            S none, lent;
            none.nothingCached = lent.nothingCached = true;
            const Did a = reads(nullptr, "", files, two, flip, nullptr, freeB, &none);
            const bool all = a.has(" 0.0 MB for nvCOMP");
            host += all && none.startShort;
            lent.base = (void*)(uintptr_t)block;
            lent.bytes = none.needed;
            const Did b = reads(nullptr, "", files, two, flip, nullptr, freeB, &lent);
            says += " "+std::to_string(none.needed >> 20);
            if(!w.ok || !a.ok || !b.ok || none.needed > blockBytes || b.number("made its own ") != 0 || !lent.used || lent.used > lent.bytes || b.has(" 0.0 MB for nvCOMP"))
                off += " | "+std::to_string(freeB/MiB)+" MiB free, "+(all ? "all by the CPU" : "in part by the GPU")+", startShort "+std::to_string(none.startShort)+": "+std::to_string(none.needed)+" told, a block of that: "+std::to_string(lent.needed)+
                       " needed, "+std::to_string(lent.used)+" used, startShort "+std::to_string(lent.startShort)+", "+std::to_string(b.number("made its own "))+" MiB made beside it; "+w.err+a.err+b.err;
        }
        check(off.empty() && host > 1, "needs, zstd and deflate, "+std::string(deflateStarted ? "deflate" : "zstd")+" started, strips of "+std::to_string(rows)+" rows: told"+says+" MiB, "+std::to_string(host)+" of 10 all by the CPU"+off);
        for(const std::string &f : files) unlink(f.c_str());
        fake_start(0);
    }
    fake_reset();
    cuCtxSetCurrent(ctx);
    fake_start(0);
    fake_free(4096*MiB);
    cuMemAlloc_v2(&out, Z*MiB);
    cuMemAlloc_v2(&block, blockBytes);
    // (strips whose frames take more than nvCOMP names: told so by a read without a block, so that the next one's block holds it all; and by one that its lender lent to)
    {
        const Kind k{512, 0, 1, false, 0, 64, 0, 61};
        const std::string f = make(k, 994);
        warm();
        fake_names(0.1);
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        // (in parts of 4 MiB too, two in the block at a time: the place at its end grows as the one at its start does. countcold: nothing learnt yet of what frames take)
        for(const bool limited : {false, true}) for(const bool keep : {false, true}){
            if(limited) setenv("CPPTIFF_GPU_PART_MAX_MB", "4", 1);
            gpuReleaseTiffBuffers();
            S none;
            none.keep = keep; none.nothingCached = true;
            const Did a = reads(nullptr, "countcold:1", {f}, {k}, false, nullptr, 4096*MiB, &none);
            gpuReleaseTiffBuffers();
            S lent;
            lent.base = (void*)(uintptr_t)block;
            lent.bytes = none.needed;
            fake_block(block, none.needed);
            const Did b = reads(nullptr, "countcold:1", {f}, {k}, false, nullptr, 4096*MiB, &lent);
            const long misplaced = fake_misplaced(), places = fake_inblock();
            const std::string wrong = fake_wrong();
            fake_block(0, 0);
            const double own = b.number("made its own ");
            check(a.ok && b.ok && !misplaced && places > 0 && none.needed <= blockBytes && lent.needed <= none.needed && lent.used >= none.needed/100*95 && own == 0,
                  "needs, keep "+std::to_string(keep)+(limited ? ", in parts of 4 MiB" : "")+", frames that take more than named: "+std::to_string(none.needed)+" told, a block of that: "+std::to_string(lent.needed)+" needed, "+
                  std::to_string(lent.used)+" used, "+std::to_string(own)+" MiB made beside it, "+std::to_string(places)+" places in it, "+std::to_string(misplaced)+" of them wrong "+wrong+"; "+a.err+b.err+(own ? b.line : ""));
            unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        }
        // (the reads with keep left their buffers in the slots)
        gpuReleaseTiffBuffers();
        Lends l;
        l.gives = true;
        l.when = S::AskAlways;
        S given;
        given.nothingCached = true;
        l.serve = 9;
        const Did c = reads(&l, "borrow:1,nvcount:0,countcold:1", {f}, {k}, false, nullptr, shortFree, &given);
        S lent;
        lent.base = (void*)(uintptr_t)block;
        lent.bytes = given.needed;
        const Did d = reads(nullptr, "countcold:1", {f}, {k}, false, nullptr, 4096*MiB, &lent);
        check(c.ok && d.ok && l.asked == 1 && lent.needed <= given.needed, "needs, the same, lent a block in the middle of the read: "+told(l)+", "+std::to_string(given.needed)+" told, a block of that: "+
              std::to_string(lent.needed)+" needed; "+c.err+d.err);
        fake_names(3.05);
        unlink(f.c_str());
    }
}
// (the groups beside a list in a file of their own, tests/gpuask_groups.txt: one that a merge of two changes to this file leaves out fails)
static void listed(const std::map<std::string, int> &have){
    std::ifstream in(std::string(GPUASK_SOURCES)+"/../tests/gpuask_groups.txt");
    std::map<std::string, int> want;
    std::string name, why;
    for(int n; in >> name >> n;) want[name] = n;
    for(auto &x : want) if(!have.count(x.first)) why += " "+x.first+" is left out;"; else if(have.at(x.first) != x.second) why += " "+x.first+" has "+std::to_string(have.at(x.first))+" checks, not "+std::to_string(x.second)+";";
    for(auto &x : have) if(!want.count(x.first)) why += " "+x.first+" is not in the list;";
    check(!want.empty() && why.empty(), "the "+std::to_string(want.size())+" groups of tests/gpuask_groups.txt:"+why);
}
// What asking cost a read is not in what the forecast learns of the read's own way, and nothing else is taken off: a question of 80 ms with nothing at its end, beside work of the
// program's that ends before it, just after it and long after it, for reads whose own way is the GPU's and the CPU's
static void asking(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    // (first, as every question in vain below is followed by a pause)
    // (one question of 120 ms, as where another program holds up a call: the next small reads ask all the same)
    int asked = 0;
    std::string did;
    for(int i = 0; i < 3; i++){
        Lends l;
        l.gives = true;
        if(!i) l.ms = 120;
        const Did d = read(&l, "borrow:2,sayslend:1", s);
        asked += d.ok && l.asked == 1;
        did += "; "+d.err+d.line;
    }
    check(asked == 3, "asking, after a question of 120 ms: "+std::to_string(3 - asked)+" of 3 did not ask"+(asked == 3 ? "" : did));
    for(const bool byCpu : {false, true}) for(const double work : {5., 50., 500.}){
        const auto go = [&](Lends &l, const std::string &hooks, const bool busy){
            usleep(5000);
            if(busy) kernelNext(s, work);
            return read(&l, (hooks+(byCpu ? ",shortread:1" : "")).c_str(), s);
        };
        const auto own = [&](const int n){
            Did d;
            for(int i = 0; i < n; i++){ Lends l; d = go(l, "borrow:1", false); }
            return d.number("zero ");
        };
        // (up to six times, each learnt anew: other programs on the machine can make the reads of one take half as long again, but what a wrong count adds or takes off is in every one)
        bool good = false;
        did.clear();
        for(int k = 0; k < 6 && !good; k++){
            const double zero = own(8);
            std::string lines;
            for(int i = 0; i < 4; i++){ Lends l; l.ms = 80; lines += "; "+go(l, "borrow:1", true).line; }
            const double after = own(1);
            good = after > 0.8*zero && after < 1.25*zero;
            did += (k ? "; again " : " ")+std::to_string(after)+" ms, "+std::to_string(zero)+" before"+lines;
        }
        check(good, std::string("asking, own way the ")+(byCpu ? "CPU's" : "GPU's")+", work of "+std::to_string((int)work)+" ms: told to take"+did);
    }
}
// Is the stream empty? One that is may not say so at once, so a read asks for up to 1 ms, but only once where enough reads in a row were behind longer work of the program's (StreamLook, src/gpu/lendkept.h).
// By this program's clock. work: in ms; 0.6 stands for an empty stream that is late to say so; empty, least, most: what the read finds, and how long it takes to
struct Step { double work; bool empty; double least, most; };
static void emptyLooks(const std::string &name, void* s, const std::vector<std::string> &f, const std::vector<Kind> &k, const std::vector<Step> &steps){
    int step = 0;
    for(const Step &x : steps){
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        if(x.work > 0) fake_kernel(s, x.work, 0, 0, 0);
        Lends l;
        const Did d = reads(&l, "borrow:2,sayslend:0,shortread:0,nap:2000", f, k, false, s, 88*MiB);
        const double took = d.number("question ");
        check(d.ok && d.has("(empty)") == x.empty && took >= x.least && took < x.most, name+", is the stream empty, read "+std::to_string(step++)+", work of "+std::to_string(x.work)+" ms: "+(x.empty ? "empty" : "busy")+", found out in "+
              std::to_string(took)+" ms: "+d.err+d.line);
    }
}
// Loops of two and three reads a step, of which the later ones find a stream that is empty but says so late: none may be taken for busy, or not again, whatever the first read of each step is behind
static void pairs(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{make(k[0], 0)};
    { Lends l; reads(&l, "borrow:2,sayslend:0", f, k, false, s, shortFree); }
    clockNs = Clock::now().time_since_epoch().count();
    const Step vain{50, false, 0.9, 1.2}, quick{50, false, 0, 0.1}, late{0.6, true, 0.2, 0.9}, wrong{0.6, false, 0, 0.1}, empty{0, true, 0, 0.1};
    emptyLooks("pairs, late", s, f, k, {vain, late, vain, late, vain, late, vain, late});
    emptyLooks("pairs, at once", s, f, k, {vain, empty, vain, empty, quick, empty, quick, empty});
    emptyLooks("pairs, two and one", s, f, k, {wrong, vain, vain, late, vain, vain, late, vain, vain, late});
    // (reads that borrow behind such work count as well)
    int lent = 0;
    for(int i = 0; i < 4; i++){
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        fake_kernel(s, 50, 0, 0, 0);
        Lends l;
        l.gives = true;
        const Did d = reads(&l, "borrow:2,sayslend:1,shortread:0,nap:2000", f, k, false, s, 88*MiB);
        lent += d.ok && d.has("lending: lent");
    }
    check(lent == 4, "pairs, lent: "+std::to_string(lent)+" of 4 reads behind 50 ms of work");
    emptyLooks("pairs, after loans", s, f, k, {quick});
    unlink(f[0].c_str());
}
// What asking costs a read is the time by which it ends later because it asked. Beside 5 (the CPU's way: 17), 50 and 500 ms of the program's own work, for reads whose own way is the GPU's and
// the CPU's, with a lender that says Unread first, so that the read waits for that work before it asks again: with a block, with none and with one it cannot use, whether later
// reads ask, and what the pause goes by. By a clock of this program's own (clockNs): it shows what the account does with a wait, not that the wait works in real time, which
// the groups busy, behind and threads do
static void waits(){
    void* s = nullptr;
    cuStreamCreate(&s, 1);
    warm(s);
    const std::vector<Kind> k{{16, 0, 1, false, 0, 64}};
    const std::vector<std::string> f{make(k[0], 0)};
    // (one that asks first: whether this system counts a thread's waits is looked at once, by a sleep)
    { Lends l; reads(&l, "borrow:2,sayslend:0", f, k, false, s, shortFree); }
    // (the first strips take 2 ms to read where the GPU decodes and 16 where the CPU does, the hook nap: all else takes no time. The library learns the 16 ms as what the CPU's way needs)
    clockNs = Clock::now().time_since_epoch().count();
    const auto sleeps = [](const double ms){ std::this_thread::sleep_for(std::chrono::microseconds((long)(1e3*ms))); };
    // (the library and the driver's stand-in must go by it as well: a read that sleeps for 10 s behind 20 s of the program's work says that it took both, and takes no such time. It teaches nothing)
    const auto machine = []{ struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return 1e3*(double)t.tv_sec + 1e-6*(double)t.tv_nsec; };
    std::signal(SIGALRM, [](int){ static const char why[] = "FAIL waits: the library or the driver's stand-in sleeps by the machine's clock, not by this program's\n"; if(write(1, why, sizeof why - 1)){} _exit(1); });
    alarm(60);
    fake_kernel(s, 20000, 0, 0, 0);
    Lends one;
    const double began = machine();
    const Did d = reads(&one, "borrow:2,sayslend:0,shortread:1,nap:10000000,readin:0", f, k, false, s, shortFree);
    alarm(0);
    const double machines = machine() - began, whole = d.number(", end ");
    const bool ours = d.ok && whole > 29990 && whole < 30100 && machines < 9000;
    check(ours, "waits: the library and the driver's stand-in go by this program's clock: a read of 10 s behind 20 s of work told as "+std::to_string(whole)+" ms, in "+std::to_string(machines)+" ms: "+d.err+d.line);
    if(!ours) return;     // (nothing below would hold by the machine's)
    // (short work beside the CPU's way: over before the strips are read, 16 ms, but longer than the CPU needs to decode them: so clearly less is lost than the question took)
    for(const bool byCpu : {false, true}) for(const double work : {byCpu ? 17. : 5., 50., 500.}){
        const std::string name = std::string("waits, own way the ")+(byCpu ? "CPU's" : "GPU's")+", work of "+std::to_string((int)work)+" ms: ";
        int number = 0;
        const auto go = [&](Lends &l, const std::string &hooks, const bool busy){
            sleeps(5);
            // (each time 1 % shorter, so that it never goes on for longer than the last reads saw: then a read that wins little gives up)
            if(busy) fake_kernel(s, work*(1 - 0.01*number++), 0, 0, 0);
            return reads(&l, (hooks+(byCpu ? ",shortread:1,nap:16000" : ",shortread:0,nap:2000")).c_str(), f, k, false, s, byCpu ? shortFree : 88*MiB);
        };
        // (so that the pinned buffer holds all the strips: a read by the CPU leaves such a one)
        { Lends l; reads(&l, "borrow:2,sayslend:0,shortread:1,nap:16000", f, k, false, s, shortFree); }
        const double least = std::max(0.0, 0.5*work - 10);
        int asked = 0, high = 0;
        double lost = 0;     // (the account of what borrowing may cost, as the last read left it)
        std::string prices;
        const auto lends = [&](std::string &did){
            Lends l;
            l.gives = l.unread = true;
            const Did d = go(l, "borrow:2,sayslend:1", true);
            const bool one = d.ok && told(l) == "lend lend back 3/0 (3/0)" && d.has(byCpu ? "by the CPU/" : "by the GPU/") && d.number("stood ") >= least;
            if(!one) did += "; "+d.err+told(l)+" "+d.line;
            // (told at the second question: for how long the block would be out from there on, and what the read takes from there on without it. That work is over)
            asked += l.asked > 0;
            lost = d.number("lost ");
            high += l.offers.empty() || l.offers[0].ms > 0.5*work || l.zeroMs > 0.5*work;
            if(!l.offers.empty()) prices += " "+std::to_string(l.offers[0].ms)+"/"+std::to_string(l.zeroMs);
            return one;
        };
        std::string did, no;
        // (reads that say how long that work goes on now)
        for(int i = 0; i < 3; i++){ Lends l; go(l, "borrow:2,sayslend:0", true); }
        int fine = 0;
        for(int i = 0; i < 12; i++) fine += lends(did);
        check(fine == 12, name+"each given a block: "+std::to_string(12 - asked)+" of 12 did not ask, "+std::to_string(fine)+" waited and got it"+did);
        if(work > 100) check(!high, name+"the second question's times, the block's and without it, hold that work in "+std::to_string(high)+" of 12 reads:"+prices);
        for(const bool unused : {false, true}){
            Lends l;
            l.unread = true;
            l.gives = unused;
            l.bad = unused ? 1 : 0;
            const double before = lost;
            const Did d = go(l, "borrow:2,sayslend:1", true);
            // (all but the wait is lost: the strips are read again. The wait only for as long as the CPU would have decoded meanwhile)
            const double all = d.number("question "), own = d.number("its own work "), stood = d.number("stood "), pause = d.number("pause "), cost = pause/50;
            // (it costs no more than what of the question did not wait: the strips, which take the time here, are read before that wait, and once more after a no)
            const bool right = cost > (work < 20 ? 0.05 : byCpu ? 5 : 0.3) && cost < all - (work < 20 ? 0 : stood) + 0.01, booked = std::fabs(d.number("lost ") - before - cost) < 0.1;
            sleeps(std::max(0.0, pause) + 5);
            no.clear();
            const bool asksOn = lends(no);
            check(d.ok && told(l) == (unused ? "lend lend back 2/3 (2/3)" : "lend lend (1/0)") && stood >= least && right && booked && own > 0.05 && own < cost + 0.01 && own < all - stood + 0.01 && asksOn, name+(unused ? "a block it cannot use" : "nothing")+": asking took "+std::to_string(all)+", waited "+std::to_string(stood)+
                  " of it, a pause for "+std::to_string(cost)+" ms, its own work "+std::to_string(own)+", booked "+std::to_string(d.number("lost ") - before)+": "+told(l)+" "+d.err+d.line+"; after the pause"+no);
        }
        if(byCpu && work == 50){
            // (strips that are read at once, and a CPU's way that needs as long as the reads before took: while it waited the CPU would have decoded them, so that time is lost. But no work of the
            // library's own: that is only what of the question neither waited nor was the lender's, 1.5 ms for each answer here, and what the pause goes by. By this clock next to nothing, as it does not
            // wait to see the stream empty: the reads before were behind such work)
            Lends l;
            l.unread = true;
            l.ms = 1.5;
            const double before = lost;
            const Did d = go(l, "borrow:2,sayslend:1,nap:0,readin:0", true);
            const double all = d.number("question "), own = d.number("its own work "), stood = d.number("stood "), cost = d.number("asking cost ");
            sleeps(std::max(0.0, d.number("pause ")) + 5);
            check(d.ok && told(l) == "lend lend (1/0)" && all - stood < 5 && cost > 5 && cost < 16.1 && own > 0 && own < 0.2 && std::fabs(d.number("lost ") - before - cost) < 0.1, name+"nothing, for strips read at once: asking took "+
                  std::to_string(all)+", waited "+std::to_string(stood)+" of it, cost "+std::to_string(cost)+", its own work "+std::to_string(own)+", booked "+std::to_string(d.number("lost ") - before)+": "+told(l)+" "+d.err+d.line);
        }
        if(work > 20) continue;
        // (a lender that takes its time over a no: that is in what asking cost, and not in the library's own work of it, next to nothing here as well)
        Lends l;
        l.ms = 40;
        const Did d = go(l, "borrow:2,sayslend:1", true);
        const double cost = d.number("asking cost "), own = d.number("its own work ");
        sleeps(std::max(0.0, d.number("pause ")) + 5);
        check(d.ok && l.asked == 1 && cost > 33 && cost < 60 && own > 0 && own < 0.2, name+"40 ms for a no: "+std::to_string(cost)+" ms, "+std::to_string(own)+" of them its own work: "+told(l)+" "+d.err+d.line);
    }
    emptyLooks("waits", s, f, k, {{0.6, false, 0, 0.1}, {0.6, true, 0.2, 0.9}, {50, false, 0.9, 1.2}, {50, false, 0.9, 1.2}, {50, false, 0.9, 1.2}, {50, false, 0.9, 1.2}, {50, false, 0, 0.1}, {0, true, 0, 0.1}, {50, false, 0, 0.1},
        {0.6, false, 0, 0.1}, {0.6, true, 0.2, 0.9}});
    unlink(f[0].c_str());
}
int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    folder = dir;
    path = dir+"/ask.tif";
    values.resize(X*Y*Z);
    for(size_t i = 0; i < values.size(); i++) values[i] = (uint16_t)(i%X < 300 ? (i/4 + i%13)*2654435761u >> (20 + (i >> 24)%3) : i/X);
    // (each with the number of its checks, so that none is left out unseen)
    struct Group { const char* name; void (*run)(); int checks; };
    const std::vector<Group> all{{"asking", asking, 7}, {"waits", waits, 35}, {"pairs", pairs, 28}, {"nothing", nothing, 7}, {"refused", refused, 17}, {"busy", busy, 16}, {"pauses", pauses, 13}, {"counted", counted, 18}, {"records", records, 24}, {"own", own, 1}, {"wrapper", wrapper, 9}, {"parts", parts, 320}, {"edge", edge, 24}, {"made", made, 3}, {"shortlast", shortLast, 15}, {"sameoffers", sameOffers, 2}, {"slowlook", slowLook, 12}, {"costs", costs, 16}, {"storage", storage, 10}, {"uncounted", uncounted, 2},
                                 {"capture", capture, 36}, {"none", none, 4}, {"exchanged", exchanged, 6}, {"context", context, 1},
                                 {"serve", serve, 24}, {"taken", taken, 9}, {"piece", piece, 10}, {"half", half, 2}, {"offered", offered, 11}, {"ends", ends, 34}, {"lost", lost, 2}, {"lostused", lostused, 1}, {"escaped", escaped, 1}, {"escapedearly", escapedearly, 1}, {"unwound", unwound, 1}, {"hung", hung, 1}, {"inuse", inuse, 15},
                                 {"grow", grow, 16}, {"unread", unread, 50}, {"apart", apart, 38}, {"damage", damage, 8}, {"inside", inside, 7}, {"strict", strictly, 14}, {"threads", threads, 4}, {"behind", behind, 14}, {"once", once, 21}, {"locks", locks, 6}, {"captured", captured, 12}, {"band", band, 18}, {"due", due, 4}, {"refusedthen", refusedThen, 2}, {"booked", booked, 10}, {"byturns", byTurns, 6}, {"stalled", stalled, 1}, {"price", price, 1}, {"little", little, 2}, {"narrow", narrow, 12}, {"startfits", startFits_, 5}, {"needs", needs, 36}};
    if(argc > 3 && !std::strcmp(argv[2], "in")){
        omp_set_num_threads(2);
        for(auto &x : all) if(!std::strcmp(x.name, argv[3])){
            if(cuInit(0) || cuDevicePrimaryCtxRetain(&ctx, 0) || cuCtxSetCurrent(ctx) || cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ std::printf("FAIL no stand-in\n"); return 1; }
            errPath = dir+"/ask_"+std::string(x.name)+(std::getenv("INUSE_STOP") ? "_"+std::to_string(getpid()) : "")+".txt";
            errTo = open(errPath.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_APPEND, 0600);
            const int was = dup(2);
            dup2(errTo, 2);
            x.run();
            if(checks != x.checks) check(false, std::string(x.name)+": "+std::to_string(checks)+" checks made, not "+std::to_string(x.checks));
            dup2(was, 2);
            unlink(errPath.c_str());
            std::fflush(stdout);
            _exit(failures ? 1 : 0);
        }
        return 2;
    }
    if(argc < 3 || !std::strcmp(argv[2], "list")){
        std::map<std::string, int> have;
        for(auto &x : all) have[x.name] = x.checks;
        listed(have);
        if(argc > 2) return failures ? 1 : 0;
    }
    TIFF* const t = TIFFOpen(path.c_str(), "w");
    bool ok = t != nullptr;
    for(uint64_t z = 0; ok && z < Z; z++){
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
        TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 16);
        for(uint64_t q = 0; ok && q < Y/16; q++) ok = TIFFWriteEncodedStrip(t, (uint32_t)q, values.data() + (z*Y + q*16)*X, (tmsize_t)(16*X*2)) >= 0;
        ok = ok && TIFFWriteDirectory(t);
    }
    if(t) TIFFClose(t);
    if(!ok){ std::printf("FAIL no file\n"); return 1; }
    std::string bad;
    int ran = 0;
    for(auto &x : all) if(argc < 3 || !std::strcmp(x.name, argv[2])){
        ran++;
        // (storage: with threads that sleep at once where they wait for each other, so that such a wait, if it is counted, is seen at every read)
        const int st = std::system((std::string(std::strcmp(x.name, "storage") ? "" : "OMP_WAIT_POLICY=passive ")+"timeout 300 '"+std::string(argv[0])+"' '"+dir+"' in "+x.name).c_str());
        if(st) bad += std::string(" ")+x.name+" ("+std::to_string(WIFEXITED(st) ? WEXITSTATUS(st) : -st)+")";
    }
    unlink(path.c_str());
    if(!ran) bad = " no such checks";
    if(failures) bad += " list";
    std::printf("GPU reads that ask, %d groups: %s%s\n", ran, bad.empty() ? "all checks passed" : "FAILED:", bad.c_str());
    return bad.empty() ? 0 : 1;
}
