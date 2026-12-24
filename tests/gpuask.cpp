// GPU reads short of GPU memory that may ask their caller's allocator for some (GpuTiffScratch::Lender), without a GPU: tests/fakecuda.cpp stands in for
// the driver and tests/fakenvcomp6.cpp for nvCOMP. Usage: gpuAskTest <folder> [<name>]: all, or those checks alone; each in a process of its own.
// Needs the environment that CMakeLists.txt gives its test. The library's switch is off as it is shipped; CPPTIFF_GPU_TEST_FAIL turns it on here.
//   nothing   a lender that has nothing: the values, and call for call the driver's calls, of the read that asks nobody, plus one event
//   refused   the driver refuses one of the events or the stream that a question needs, once and always: the same, and nothing is freed for it
//   busy      whether the program's work on the caller's stream is done, and how long it went on: a lender that takes its time, kernels on the stream
//             and on stream 0
//   records   one event a read on the caller's stream, no question for the stream
//   own       two threads with streams of their own, on which a kernel writes the output before the read: each read waits for its own
//   parts     the number of parts told to the forecast for the read's own way is the number it then runs, for strips and tiles of many sizes
//   edge      reads with the switch off, at amounts of free memory where the parts change: as many as before a read planned its own way before it asked, and
//             where that way is the CPU no GPU buffer is asked for
//   storage   a read that waited for storage teaches nothing; where a thread's waits are not counted none does, said once
//   capture   a capture of another stream by another thread, begun before the read: whole
//   none      no question: a cold file, a read with room, a pause, a lender's own read
//   context   a thread with no current context: every event is destroyed, with one
#include <atomic>
#include <chrono>
#include <cstdio>
#include <sys/resource.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <omp.h>
#include "gpureadtiff.h"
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
static double since(const Clock::time_point t){ return 1e3*std::chrono::duration<double>(Clock::now() - t).count(); }
static void* fn(const char* n){ static void* const l = dlopen("libcuda.so.1", RTLD_NOW); void* const p = l ? dlsym(l, n) : nullptr; if(!p){ std::printf("FAIL no stand-in's %s\n", n); std::exit(1); } return p; }
#define F(ret, name, ...) static const auto name = (ret(*)(__VA_ARGS__))fn(#name)
F(void, fake_free, uint64_t); F(void, fake_log, int); F(long, fake_logged, int, char*, size_t); F(void, fake_kernel, void*, double, Ptr, size_t, int);
F(void, fake_seen, void*); F(long, fake_records, void); F(long, fake_streamqueries, void); F(long, fake_eventsleft, void); F(long, fake_nocontext, void); F(void, fake_makes, int, long, long);
F(int, cuInit, unsigned); F(int, cuDevicePrimaryCtxRetain, void**, int); F(int, cuCtxSetCurrent, void*); F(int, cuMemAlloc_v2, Ptr*, size_t); F(int, cuMemFree_v2, Ptr);
F(int, cuStreamCreate, void**, unsigned); F(int, cuStreamSynchronize, void*); F(int, cuStreamBeginCapture_v2, void*, int); F(int, cuStreamEndCapture, void*, void**);
F(uint64_t, fake_used, void); F(uint64_t, fake_pinnedheld, void);

static std::vector<uint16_t> values;
static std::string path;
static void* ctx = nullptr;
static Ptr out = 0, block = 0;
static const uint64_t blockBytes = 512*MiB, shortFree = 40*MiB;

// The lender: gives nothing, or its block for the last offer (the smallest); takes ms; runs inside in its question
struct Lends : S::Lender {
    double ms = 0;
    bool gives = false;
    int asked = 0, back_ = 0;
    std::vector<S::Offer> offers;
    double zeroMs = 0;
    std::function<void()> inside;
    Lends(){
        arg = this;
        lend = [](void* me, const S::Need* n, S::Piece* p) -> uint64_t {
            Lends &l = *(Lends*)me;
            l.asked++;
            l.offers.assign(n->offers, n->offers + n->count);
            l.zeroMs = n->zeroMs;
            if(l.ms > 0) std::this_thread::sleep_for(std::chrono::microseconds((long)(1000*l.ms)));
            if(l.inside) l.inside();
            if(!l.gives) return 0;
            for(uint64_t k = 0; k < n->count; k++) if(n->offers[k].bytes <= blockBytes){ p[0].base = (void*)(uintptr_t)block; p[0].bytes = n->offers[k].bytes; return k + 1; }
            return 0;
        };
        back = [](void* me, uint64_t, uint64_t){ ((Lends*)me)->back_++; };
    }
};
// What a read leaves: its error, whether its values are right, and the line that the hook lendsays has it write
struct Did { bool ok = false; std::string err, line; double ms = 0;
    bool has(const char* w) const { return line.find(w) != std::string::npos; }
    double number(const char* w, const int nth = 0) const { size_t at = 0; for(int k = 0; k <= nth; k++) at = line.find(w, k ? at + 1 : 0); return at == std::string::npos ? -99 : std::atof(line.c_str() + at + std::strlen(w)); }
    std::string state() const { const size_t at = line.find("state "); return at == std::string::npos ? "" : line.substr(at, 22); }
};
static int errTo = -1;
static std::string errPath;
static std::string said(){
    static long at = 0;
    std::fflush(stderr);
    std::string t;
    if(FILE* f = std::fopen(errPath.c_str(), "r")){ std::fseek(f, at, SEEK_SET); char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, f))) t.append(b, n); at += (long)t.size(); std::fclose(f); }
    return t;
}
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
typedef std::map<std::string, long> Calls;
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
        usleep(700000);    // (past the pause after a question in vain)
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
    usleep(700000);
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
    check(d.ok && !l.asked && !d.has("pause 0"), "refused: the stream, beside a kernel: "+d.line);
    usleep(1000*(long)d.number("pause "));
    d = read(&l, "borrow:2,sayslend:1", s);
    check(d.ok && l.asked == 1 && d.has("(empty)"), "refused: a question on an empty stream all the same: "+d.line);
    usleep(1000*(long)d.number("pause "));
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
        for(int k = 0; k < 4; k++){
            // (on stream 0, where cuStreamQuery of a blocking stream says that nothing is there)
            kernelNext(blocks ? nullptr : s, 50);
            l.asked = 0;
            d = read(&l, on, s);
            const double b = d.number("busy ", 1);
            // (the first beside a kernel makes the stream, the second knows how long that went on, the third is told. With the second stream it is there)
            check(d.ok && !d.has("(empty)") && (k || blocks ? b > 40 && b < 51 : b < 0), name+"beside a kernel of 50 ms, read "+std::to_string(k)+": "+d.line);
            if(k > 1) check(d.number("busy ", 0) > 40, name+"told: "+std::to_string(d.number("busy ", 0)));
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
            const Did d = read(way ? &l : nullptr, way == 1 ? "" : "borrow:1", s);
            check(d.ok && fake_records() == 1 && !fake_streamqueries() && l.asked == (way > 1 ? k + 1 : 0), std::string("records: ")+(way == 0 ? "no lender" : way == 1 ? "the switch off" : way == 2 ? "lent nothing" : "lent and given back")+(kernel ? ", a kernel there" : "")+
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
            check(ok && (told == 0 || told == ran && toldCpu == ranCpu), std::string("parts, ")+k.what+", "+std::to_string(freeB)+" MiB free: told "+std::to_string((int)told)+", ran "+std::to_string((int)ran)+"; "+err+d.line);
        }
        for(auto &f : files) unlink(f.c_str());
    }
}
// (the numbers: of the reads of the library before this plan was made, on this stand-in)
// (32 KiB strips of zstd, 39040 KiB free: whether a read goes by the GPU is settled by the size that nvCOMP names, not by what its strips are thought to
// take, since a count that gave such a read room took up to 1.43 times as long on the GPU as the CPU does)
static void edge(){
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
            fake_free((uint64_t)c.kib << 10);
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
            check(ok && parts == c.parts && (made > 0) == (c.parts > 0), std::string("edge, ")+k.sort.what+", "+std::to_string(c.kib)+" KiB free: "+std::to_string(parts)+" parts, "+std::to_string(c.parts)+" wanted, "+std::to_string(made)+" GPU buffers asked for; "+err+(parts == c.parts ? "" : line));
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
    for(const uint64_t rows : {100, 400}){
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
            usleep(700000);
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
}
// (the system calls that count a thread's waits: seen here on their way)
static std::atomic<long> looks{0};
extern "C" int getrusage(__rusage_who_t who, struct rusage* const to) noexcept { looks++; return (int)syscall(SYS_getrusage, who, to); }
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
    for(int k = 0; k < 3; k++){ d = read(&l, "borrow:2,sayslend:0,slowread:5"); check(d.ok && d.has("waited for its storage") && d.state() == before, "storage: a read that waits: "+d.line+before); }
    taught = 0;
    for(int k = 0; k < 20; k++){ d = read(&l, no); taught += d.has("| taught |"); }
    check(taught >= 18, "storage: "+std::to_string(taught)+" of 20 warm reads after it teach");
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
        // (a lender's block goes back as it came: no part runs in it yet)
        const bool same = now == path, lent = !untouched(block, blockBytes);
        check((same ? ok && right(wide) && lent == before && (before || l.asked == 1) : !ok && err.find("was changed while it was read") != std::string::npos && untouched(wide, (Z + 16)*MiB) && !lent && !l.asked) && l.asked == l.back_ && fake_used() == held,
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

static void* nv(const char* n){ static void* const l = dlopen(std::getenv("CPPTIFF_NVCOMP_LIBRARY"), RTLD_NOW); void* const p = l ? dlsym(l, n) : nullptr; if(!p){ std::printf("FAIL no stand-in's %s\n", n); std::exit(1); } return p; }
static std::string folder;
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
        int differ = 0, cells = 0, wrong = 0, asked = 0, unasked = 0;
        std::map<std::string, int> ways;
        for(uint64_t freeB = state == 2 ? 2 : 10; freeB <= (state == 2 ? 100u : 190u); freeB += 2){
            std::string saw[2];
            for(int arm = 0; arm < 2; arm++){    // (0; as the forecast says, which says yes)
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
                    std::string err;
                    const uint8_t bad = gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)at}}, false, nullptr, 2, err, l ? &s : nullptr);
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
                    saw[arm] += once(arm ? &l : nullptr, arm ? ",borrow:2,sayslend:1" : "");
                    if(arm && !k) (l.asked ? asked : unasked)++;
                }
            }
            cells++;
            ways[saw[0]]++;
            if(saw[1] != saw[0] && ++differ <= 12) why += "\n     "+std::to_string(freeB)+" MiB free, 0: "+saw[0]+" forecast: "+saw[1];
        }
        fake_start(0);
        fake_moduletakes(0);
        unlink(f.c_str());
        std::string all;
        for(auto &x : ways) all += "\n     "+std::to_string(x.second)+" x "+x.first;
        // (asked: only of zstd, and once nvCOMP has started)
        check(!differ && !wrong && (asked > 0) == (state == 2 && codec == COMPRESSION_ZSTD) && ways.size() > 2, std::string("narrow, ")+(codec == COMPRESSION_ZSTD ? "zstd" : "deflate")+(state == 2 ? ", nvCOMP started: " : state ? ", the start's memory taken: " : ", not taken: ")+std::to_string(cells)+" amounts, "+
              std::to_string(differ)+" otherwise than with 0, "+std::to_string(wrong)+" wrong, "+std::to_string(asked)+" first reads asked, "+std::to_string(unasked)+" did not;"+why+(differ ? "" : all));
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
int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    folder = dir;
    path = dir+"/ask.tif";
    values.resize(X*Y*Z);
    for(size_t i = 0; i < values.size(); i++) values[i] = (uint16_t)(i%X < 300 ? (i/4 + i%13)*2654435761u >> (20 + (i >> 24)%3) : i/X);
    // (each with the number of its checks, so that none is left out unseen)
    struct Group { const char* name; void (*run)(); int checks; };
    const std::vector<Group> all{{"asking", asking, 7}, {"nothing", nothing, 7}, {"refused", refused, 17}, {"busy", busy, 16}, {"records", records, 24}, {"own", own, 1}, {"wrapper", wrapper, 9}, {"parts", parts, 320}, {"edge", edge, 24}, {"made", made, 3}, {"slowlook", slowLook, 6}, {"shortlast", shortLast, 10}, {"sameoffers", sameOffers, 2}, {"storage", storage, 7}, {"uncounted", uncounted, 2},
                                 {"capture", capture, 36}, {"none", none, 4}, {"exchanged", exchanged, 6}, {"context", context, 1}, {"narrow", narrow, 6}};
    if(argc > 3 && !std::strcmp(argv[2], "in")){
        omp_set_num_threads(2);
        for(auto &x : all) if(!std::strcmp(x.name, argv[3])){
            if(cuInit(0) || cuDevicePrimaryCtxRetain(&ctx, 0) || cuCtxSetCurrent(ctx) || cuMemAlloc_v2(&out, Z*MiB) || cuMemAlloc_v2(&block, blockBytes)){ std::printf("FAIL no stand-in\n"); return 1; }
            errPath = dir+"/ask_"+std::string(x.name)+".txt";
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
