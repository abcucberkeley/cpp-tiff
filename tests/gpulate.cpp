// nvCOMP started at the end of a read only so that later reads can borrow (lateStart in src/gpureadtiff.cpp), without a GPU: beside tests/fakecuda.cpp built with what
// a start asks a driver for (FAKE_START) and tests/fakenvcomp6.cpp. Groups, each in a process of its own:
//   mark0, mark1   the start made, then every loan refused: each read goes the way it goes with CPPTIFF_GPU_LEND=0, over the free memory in steps of 2 MiB, with the
//                  memory for kernels that print taken by the start (0) or there already (1): zstd in parts and whole, deflate, LZW, strips as stored, all in one file
//   when           at which read it is made and which reads borrow, by the account (LateAccount); a start that takes long: the loans wait
//   looks          looks that take longer than one read adds to the account: the second that finds the GPU free makes the start, however many reads lie between
//   says           what CPPTIFF_GPU_PROFILE prints of the start
//   early          the reads before the time spent could allow a start: the calls of a read with the start switched off
//   behind         reads that begin behind the program's own GPU work, as in a training loop
//   never          with which switches, streams and answers it is not made, and what such a program calls in the driver
//   room           the free memory and the idle memory that it asks for, to the MiB
//   others         several threads; a refused start; nvCOMP's own start failing; a child made by fork; a new context
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <omp.h>
#include "gpureadtiff.h"
#include "tiffio.h"
typedef unsigned long long Ptr;
typedef GpuTiffScratch S;
typedef std::chrono::steady_clock Clock;
static const uint64_t MiB = 1 << 20, X = 1024, Y = 512;    // (slices of 1 MiB)
static int failures = 0, checks = 0;
static void check(const bool ok, const std::string &what){
    checks++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}
static void* of(const char* lib, const char* n){ void* const l = dlopen(lib, RTLD_NOW); void* const p = l ? dlsym(l, n) : nullptr; if(!p){ std::printf("FAIL no stand-in's %s\n", n); std::exit(1); } return p; }
#define F(ret, name, ...) static const auto name = (ret(*)(__VA_ARGS__))of("libcuda.so.1", #name)
F(void, fake_free, uint64_t); F(void, fake_log, int); F(long, fake_logged, int, char*, size_t); F(void, fake_names, int); F(long, fake_named, int, char*, size_t); F(void, fake_kernel, void*, double, Ptr, size_t, int); F(void, fake_reset, void);
F(uint64_t, fake_used, void); F(long, fake_ofsize, size_t); F(uint64_t, fake_pinnedheld, void); F(void, fake_moduletakes, size_t); F(void, fake_sign, int); F(void, fake_copybusy, double); F(void, fake_piece, int); F(void, fake_lazy, int);
F(int, cuInit, unsigned); F(int, cuDevicePrimaryCtxRetain, void**, int); F(int, cuCtxSetCurrent, void*); F(int, cuMemAlloc_v2, Ptr*, size_t); F(int, cuMemGetInfo_v2, size_t*, size_t*);
F(int, cuStreamCreate, void**, unsigned); F(int, cuStreamSynchronize, void*); F(int, cuStreamBeginCapture_v2, void*, int); F(int, cuStreamEndCapture, void*, void**);
#undef F
#define F(ret, name, ...) static const auto name = (ret(*)(__VA_ARGS__))of(std::getenv("CPPTIFF_NVCOMP_LIBRARY"), #name)
F(void, fake_start, size_t); F(int, fake_started, void); F(long, fake_decodes, void); F(void, fake_refusestart, int); F(void, fake_startms, int); F(long, fake_pageable, void); F(long, fake_calls, void); F(int, cuStreamQuery, void*);
#undef F
static std::string dir;
static void* ctx = nullptr;
static Ptr out = 0, block = 0;
static uint64_t outBytes = 64*MiB, blockBytes = 512*MiB;
typedef std::map<std::string, long> Calls;
static Calls calls(){ Calls m; char n[200]; for(int i = 0; const long k = fake_logged(i, n, sizeof n); i++) m[n] = k; return m; }
// (every call by the function's name, but cuEventQuery: how often the library asks whether something is done goes by the time that takes)
static Calls named(){ Calls m; char n[200]; for(int i = 0; const long k = fake_named(i, n, sizeof n); i++) m[n] = k; m.erase("cuEventQuery"); return m; }
static std::string differ(Calls a, const Calls &b){ for(auto &x : b) a[x.first] -= x.second; std::string t; for(auto &x : a) if(x.second) t += (t.empty() ? "" : ", ")+std::to_string(x.second)+" "+x.first; return t; }

// ---- The files: pages of 1 MiB in strips of 16 rows, by codec: z zstd, d deflate, l LZW, u as stored
struct File { std::string path, pages; std::vector<uint16_t> values; uint64_t bytes() const { return 2*values.size(); } };
static File make(const std::string &pages, const char* const name){
    File f;
    f.path = dir+"/late_"+name+std::to_string(getpid())+".tif";
    f.pages = pages;
    f.values.resize(pages.size()*X*Y);
    for(size_t i = 0; i < f.values.size(); i++) f.values[i] = (uint16_t)(i%X < 300 ? (i/4 + i%13)*2654435761u >> (20 + (i >> 24)%3) : i/X);
    TIFF* const t = TIFFOpen(f.path.c_str(), "w");
    bool ok = t != nullptr;
    for(size_t z = 0; ok && z < pages.size(); z++){
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
        TIFFSetField(t, TIFFTAG_COMPRESSION, pages[z] == 'z' ? COMPRESSION_ZSTD : pages[z] == 'd' ? COMPRESSION_ADOBE_DEFLATE : pages[z] == 'l' ? COMPRESSION_LZW : COMPRESSION_NONE);
        TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 16);
        for(uint64_t q = 0; ok && q < Y/16; q++) ok = TIFFWriteEncodedStrip(t, (uint32_t)q, &f.values[(z*Y + q*16)*X], (tmsize_t)(16*X*2)) >= 0;
        ok = ok && TIFFWriteDirectory(t);
    }
    if(t) TIFFClose(t);
    if(!ok) check(false, "no file "+f.path);
    return f;
}

// ---- The lender: so many MiB idle, in pools each apart; gives its block, or, told to refuse, nothing: what it is asked is counted
struct Lends : S::Lender {
    std::vector<uint64_t> idle{512};    // (MiB, by pool)
    bool gives = true, throws = false;
    std::function<void()> onLook;
    std::atomic<int> asked{0}, looks{0}, backs{0}, out{0};
    std::vector<uint64_t> looked;        // (each look's first offer, bytes)
    Lends(){
        arg = this;
        lend = [](void* me, const S::Need* n, S::Piece* p) -> uint64_t {
            Lends &l = *(Lends*)me;
            (n->onlyLook ? l.looks : l.asked)++;
            if(n->onlyLook) l.looked.push_back(n->offers[0].bytes);
            if(n->onlyLook && l.onLook) l.onLook();
            uint64_t most = 0;
            for(const uint64_t i : l.idle) most = std::max(most, i*MiB);
            for(uint64_t k = 0; k < n->count; k++) if(n->offers[k].bytes <= most){
                if(n->onlyLook) return k + 1;
                if(!l.gives) return 0;
                p[0].base = (void*)(uintptr_t)block;
                p[0].bytes = n->offers[k].bytes;
                l.out++;
                return k + 1;
            }
            return 0;
        };
        back = [](void* me, uint64_t, uint64_t){ Lends &l = *(Lends*)me; l.backs++; l.out--; };
    }
};
// ---- What a read did: its line of the hook lendsays, and how it went
static int errTo = -1;
static std::string errPath;
static std::string said(){
    static long at = 0;
    std::fflush(stderr);
    std::string t;
    if(FILE* f = std::fopen(errPath.c_str(), "r")){ std::fseek(f, at, SEEK_SET); char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, f))) t.append(b, n); at += (long)t.size(); std::fclose(f); }
    return t;
}
struct Did {
    bool ok = false; std::string err, line, way; double ms = 0;
    bool has(const char* w) const { return line.find(w) != std::string::npos; }
    double number(const char* w) const { const size_t at = line.find(w); return at == std::string::npos ? -99 : std::atof(line.c_str() + at + std::strlen(w)); }
    std::string start() const { const size_t at = line.find("late start "); return at == std::string::npos ? "" : line.substr(at + 11, line.find(',', at) - at - 11); }
};
static uint64_t startTakes = 2*MiB;
static uint64_t base = 0;     // (the device's memory in use beside the library's buffers)
// (what the library's own start decoded its first frames in, one page of the stand-in's: held until a read ends that would have started nvCOMP with 0)
static long startWork(){ return fake_ofsize((256 << 10) + (1 << 20) + 16); }
static uint64_t inUse(){ return fake_used() - 2*MiB*startWork(); }
static Did read(const File &f, S::Lender* const l, const std::string &hooks, void* const stream = nullptr){
    Did d;
    setenv("CPPTIFF_GPU_TEST_FAIL", ("lendsays:0,countcold:1,waits:0"+std::string(hooks.empty() ? "" : ",")+hooks).c_str(), 1);
    std::memset((void*)(uintptr_t)out, 0, f.bytes());
    const bool was = fake_started();
    fake_decodes();
    said();
    S s;
    s.lender = l;
    const auto t = Clock::now();
    const uint8_t r = gpuReadTiff({GpuTiffRead{f.path, {}, (void*)(uintptr_t)out}}, false, stream, 2, d.err, l ? &s : nullptr);
    d.ms = 1e3*std::chrono::duration<double>(Clock::now() - t).count();
    cuStreamSynchronize(stream);
    d.ok = !r && !std::memcmp((const void*)(uintptr_t)out, f.values.data(), f.bytes());
    d.line = said();
    // (its way: the batches of nvCOMP's, the parts, and what the library holds after it, without what a start of nvCOMP's took)
    const size_t n = d.line.find("batches: ");
    if(!was && fake_started()) base += startTakes;
    d.way = std::to_string(fake_decodes())+" by nvCOMP, "+(n == std::string::npos ? "no line" : d.line.substr(n, d.line.find(',', n) - n))+", "+std::to_string((inUse() - base) >> 10)+" KiB, "+std::to_string(fake_pinnedheld() >> 10)+" pinned"+(d.ok ? "" : " WRONG "+d.err);
    return d;
}
// (a context in which nothing has started: sign 1: the memory for kernels that print is there. The stand-in's GPU has 80 multiprocessors: their share is 40 MiB)
static void fresh(const int sign){
    fake_reset();
    cuCtxSetCurrent(ctx);
    fake_sign(sign);
    startTakes = (sign ? 2 : 40)*MiB;
    fake_start(startTakes);
    fake_moduletakes(0);
    fake_copybusy(0); fake_piece(0); fake_refusestart(0); fake_startms(0);
    fake_free(4096*MiB);
    if(cuMemAlloc_v2(&out, outBytes) || cuMemAlloc_v2(&block, blockBytes)){ std::printf("FAIL no memory\n"); std::exit(1); }
    base = fake_used();
}
static uint64_t freeNow(){ size_t f = 0, t = 0; cuMemGetInfo_v2(&f, &t); return f; }
static const std::string on = "borrow:2,", yes = "borrow:2,sayslend:1,shortread:1,";

static void mark(const int sign){
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    const File first = make(std::string(16, 'z'), "first");
    const std::vector<std::pair<const char*, std::string>> kinds{{"zstd", std::string(16, 'z')}, {"zstd, a small read", "zz"}, {"deflate", std::string(12, 'd')}, {"LZW", std::string(16, 'l')},
                                                                {"stored", std::string(16, 'u')}, {"mixed", "zdluzdluzdluzdlu"}};
    for(auto &k : kinds){
        const File f = make(k.second, "mark");
        const bool zstd = k.second[0] == 'z' && k.second.find('l') == std::string::npos;
        std::map<uint64_t, std::string> as0, as1;
        int wrong = 0, cells = 0, unmade = 0, more = 0, asked = 0, unheld = 0, over = 0;
        std::string calls1;
        uint64_t took = 0;
        for(uint64_t freeB = 10; freeB <= 190; freeB += 2){
            for(int arm = 0; arm < 2; arm++){    // (0; the start made, and every loan refused)
                fresh(sign);
                // (short of what 0's own start asks beside such a read)
                fake_free((sign ? 60 : 100)*MiB);
                Lends l;
                // (two reads by the CPU of 30 s each as they count, so that the start is made as the second ends: what it may cost is not what this looks at.
                // One that waited for its file counts for nothing: read until the start is there, within 40)
                bool started = false;
                for(int i = 0; arm ? !started && i < 40 : i < 2; i++){
                    const uint64_t before = freeNow();
                    const Did d = read(first, arm ? &l : nullptr, arm ? yes+"fixzero:30000" : "shortread:1");
                    wrong += !d.ok;
                    if(arm && (started = d.start() == "started")) took = std::max(took, before - freeNow());
                }
                unmade += arm && !started;
                const bool made = fake_started();
                gpuReleaseTiffBuffers();
                base = inUse();
                if(arm && !made) continue;
                unheld += arm && startWork() != 1;
                l.gives = false;
                const uint64_t T = arm ? took : 0;
                if(freeB*MiB < T) continue;
                fake_free(freeB*MiB - T);
                // (three reads: the way of each must be that of 0, also after the one that starts nvCOMP there)
                std::string way;
                for(int i = 0; i < 3; i++){
                    const bool was = fake_started();
                    fake_log(1);
                    const Did d = read(f, arm ? &l : nullptr, arm ? on+(i % 2 ? "sayslend:1" : "sayslend:0") : "");
                    const Calls c = calls();
                    fake_log(0);
                    wrong += !d.ok;
                    way += d.way+"; ";
                    // (a read that asks nobody calls the driver as that of 0 does, but for a start that only 0 makes)
                    static std::map<std::pair<uint64_t, int>, std::pair<Calls, bool>> of0;
                    if(!arm) of0[{freeB, i}] = {c, was == (bool)fake_started()};
                    else if(!l.asked && of0[{freeB, i}].second && as0.count(freeB)){ std::string x = differ(c, of0[{freeB, i}].first);
                        // (or as with up to that much less free, see allowed below)
                        for(uint64_t b = 2; !x.empty() && b <= (zstd ? sign ? 0 : 12 : took/MiB); b += 2) if(as0.count(freeB - b) && differ(c, of0[{freeB - b, i}].first).empty()) x.clear();
                        if(!x.empty() && d.way == as0[freeB].substr(0, d.way.size()) && more++ < 3) calls1 += "\n     "+std::to_string(freeB)+" MiB free, read "+std::to_string(i)+": "+x; }
                }
                asked += arm && l.asked;
                // (what the start decoded in is held no longer than the trial: gone once a read has gone as the one that starts nvCOMP with 0)
                static std::map<uint64_t, bool> starts0;
                if(!arm) starts0[freeB] = fake_started();
                else if(starts0[freeB] && zstd){ over++; unheld += startWork() != 0; }
                (arm ? as1 : as0)[freeB] = way;
                cells += arm;
            }
        }
        // (allowed: what a sum cannot mend, since the start's memory is gone. Of reads that start nothing or start deflate: as 0 goes with up to that much less free. Of zstd: where the
        // start's memory was not there, whole reads, for which 0 asks 12 MiB less than the start took)
        const uint64_t less = zstd ? sign ? 0 : 12 : took/MiB;
        int off = 0, allowed = 0;
        std::string why, list;
        for(auto &x : as1){
            if(x.second == as0[x.first]) continue;
            bool like = false;
            for(uint64_t b = 2; b <= less && !like; b += 2) like = as0.count(x.first - b) && as0[x.first - b] == x.second;
            if(like){ allowed++; list += " "+std::to_string(x.first); }
            else if(off++ < 6) why += "\n     "+std::to_string(x.first)+" MiB free, 0: "+as0[x.first]+"\n        after the start: "+x.second;
        }
        std::map<std::string, int> ways;
        for(auto &x : as0) ways[x.second]++;
        check(!off && !wrong && !unmade && !unheld && (over || !zstd) && cells >= (sign ? 89 : 74) && ways.size() > 1 && took >= startTakes && took <= startTakes + 2*MiB, "mark"+std::to_string(sign)+", "+k.first+": "+std::to_string(cells)+" amounts of free memory, "+std::to_string(off)+" otherwise than with 0, "+
              std::to_string(allowed)+" as with up to "+std::to_string(less)+" MiB less free ("+list+" ), "+std::to_string(ways.size())+" ways, "+std::to_string(wrong)+" wrong, "+std::to_string(unmade)+" not started, "+std::to_string(over)+" trials over, "+std::to_string(unheld)+" with the start's own block not held, or held after them, "+std::to_string(took/MiB)+" MiB taken, "+std::to_string(asked)+" asked"+why);
        check(!more, "mark"+std::to_string(sign)+", "+k.first+": the driver's calls of a read that asks nobody, "+std::to_string(more)+" with others than with 0"+calls1);
        unlink(f.path.c_str());
    }
    unlink(first.path.c_str());
}
static void mark0(){ mark(0); }
static void mark1(){ mark(1); }

// (fixed times: 61 ms by the CPU, 30 ms with a block)
static const std::string fixed = on+"shortread:1,fixzero:61,fixlent:30";
// The read as which nvCOMP must start for later ones, by the reads' own lines: the second that looks, the GPU having been free at both looks. A read looks if the forecast answers with a
// block and the account so far, 30 ms and the loan's risk are within 0.02 of the time in such reads; those between that do not look count neither way. No fixed number: how long the
// forecast is not sure depends on the reads, and a try takes longer where the CPUs are busy, since the lender's thread waits for one
struct Due {
    double lost = 0, spent = 0;
    std::vector<int> busy;     // (reads whose look found the GPU at work: told, and no more than 3)
    int row = 0, otherwise = 0, n = 0, unread = 0;   // (unread: reads that waited for their storage or for its files to open, which teach nothing by design: such a one may be there on a busy machine)
    std::string which;
    bool started = false;
    void saw(const Did &d){
        if(!started){
            // (a look that finds the GPU, or the caller's stream, at work is none of the two: on a busy machine now and then the program's step goes on for a ms more)
            const std::string look = d.start();
            const bool atWork = look == "the program's work goes on" || look == "the GPU has other work";
            if(atWork) busy.push_back(n + 1);
            row = atWork ? 0 : row + (d.has("| borrow: ") && lost + 30 + d.number(", risk ") <= 0.02*d.number(" of "));
            started = d.start() == "started";
            otherwise += started != (row == 2);
        }
        n++;
        if(d.has("| it waited for its storage |") || d.has("| opening its files took too long |")){ unread++; which += " "+std::to_string(n); }
        spent = d.number(" of ");
        lost = d.number("account ");
    }
    bool judged() const { return 4*unread <= n && busy.size() <= 3; }
    std::string says() const { return std::to_string(otherwise)+" reads that started it too early or too late, account "+std::to_string(lost)+" of "+std::to_string(spent)+", "+std::to_string(unread)+" of "+std::to_string(n)+" reads left out, which waited for their storage or for its files to open"+(unread ? ":"+which : "")+(judged() ? "" : ", more than a quarter or more than 3 looks that found the GPU at work: NOT JUDGED, which counts as failed")+(busy.empty() ? "" : ", "+std::to_string(busy.size())+" looks found the GPU at work, the last as read "+std::to_string(busy.back())+" ended"); }
};
static void when(){
    const File f = make(std::string(16, 'z'), "when");
    // (and a start of 100 ms: until 0.02 of the time is that much, no read borrows)
    for(const int start : {0, 100}){
        fresh(1);
        fake_startms(start);
        fake_free(60*MiB);
        Lends l;
        Due due;
        int madeAt = 0, made = 0, firstLoan = 0, loanDue = 0, wrong = 0, waited = 0, otherwise = 0, notSpent = 0;
        std::string way, ways;
        for(int i = 1; i <= 400 && (!firstLoan || i < firstLoan + 10); i++){
            const int before = l.asked;
            const Did d = read(f, &l, fixed);
            due.saw(d);
            wrong += !d.ok;
            // (every read by the CPU counts with its 61 ms, but one that waited for its storage)
            if(!l.backs) notSpent += std::fabs(due.spent - 61*(i - due.unread)) > 0.01;
            if(d.start() == "started"){ made++; if(!madeAt) madeAt = i; }
            // (the read after the first at which what the start and the tries took is within 0.02 of the time counted, itself checked above)
            if(madeAt && !loanDue && due.lost <= 0.02*due.spent) loanDue = i + 1;
            if(l.backs && !firstLoan) firstLoan = i;
            if(i == 2) way = d.way;
            if(madeAt && i > madeAt && !firstLoan){ waited += d.has("lending: the trial waits") && l.asked == before; otherwise += d.way != way; if(d.way != way && otherwise == 1) ways += "\n     "+std::to_string(i)+": "+d.way+", before "+way; }
            // (and any read after that which did not borrow)
            if(i == madeAt || i == firstLoan || (firstLoan && l.asked == before)) ways += "\n     "+std::to_string(i)+": "+d.line;
        }
        // (0.02 of 61 ms a read by the CPU is what the start and the tries before it took: 83 for 100.0 ms)
        check(!wrong && made == 1 && madeAt >= 26 && !due.otherwise && !notSpent && due.judged() && due.lost >= start && firstLoan == loanDue && waited == loanDue - madeAt - 1 && !otherwise && l.asked == l.backs && !l.out && l.asked >= 10,
              "when, 61 ms by the CPU, 30 with a block, a start of "+std::to_string(start)+" ms: started "+std::to_string(made)+" times, as read "+std::to_string(madeAt)+" ended ("+due.says()+"), the first loan at read "+std::to_string(firstLoan)+", due at "+std::to_string(loanDue)+
              ", between them "+std::to_string(waited)+" that said the trial waits and asked nobody, "+std::to_string(otherwise)+" that went otherwise than before, "+std::to_string(wrong)+" wrong, "+std::to_string(notSpent)+" counted otherwise; "+std::to_string(l.looks)+" looks, "+std::to_string(l.asked)+" asked, "+std::to_string(l.backs)+" given back"+ways);
    }
    {
        // (the forecast has the times of 0 from the first read that asks on, the 21st, nvCOMP started or not)
        fresh(1);
        fake_free(60*MiB);
        Lends l;
        double told = 0;
        Due due;
        for(int i = 1; i <= 27; i++){ const Did d = read(f, &l, fixed); due.saw(d); told = d.number("| reads "); }
        check(told == 27 - 20 - due.unread && due.judged(), "when: reads told to the forecast by read 27: "+std::to_string((int)told)+"; "+due.says());
    }
    unlink(f.path.c_str());
}
// (a read of 61 ms lets the account spend 1.22 ms more, and each look here takes 5: so the reads after a look are refused, and the start must come at the second look all the same. busy: the
// second look finds the program's work under way, so the first counts no more, and the start comes at the fourth)
static void looks(){
    const File f = make(std::string(16, 'z'), "looks");
    for(const bool busy : {false, true}){
        fresh(1);
        void* s = nullptr;
        cuStreamCreate(&s, 1);
        fake_free(60*MiB);
        Lends l;
        l.onLook = [&]{
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if(busy && l.looks == 2) fake_kernel(s, 50, 0, 0, 0);
        };
        int wrong = 0, made = 0, madeAt = 0, firstLoan = 0, refused = 0;
        std::string at, ways;
        Due due;
        for(int i = 1; i <= 400 && !firstLoan; i++){
            const int before = l.looks;
            const Did d = read(f, &l, fixed, s);
            due.saw(d);
            wrong += !d.ok;
            if(l.looks > before){ at += " "+std::to_string(i); ways += "\n     "+std::to_string(i)+": "+d.line; }
            else if(l.looks && !madeAt) refused += d.start() == "not enough time spent in such reads yet";
            if(d.start() == "started"){ made++; if(!madeAt) madeAt = i; }
            if(l.backs && !firstLoan) firstLoan = i;
        }
        const int least = busy ? 4 : 2;
        check(!wrong && made == 1 && l.looks == least && refused >= 2*(least - 1) && !due.otherwise && due.judged() && due.lost >= 5*least && firstLoan > madeAt && l.asked == l.backs && !l.out,
              std::string("looks of 5 ms, ")+(busy ? "the second beside the program's work" : "the GPU free")+": started "+std::to_string(made)+" times, as read "+std::to_string(madeAt)+" ended ("+due.says()+"), looks at reads"+at+", "+std::to_string(refused)+
              " reads between them refused by the account, the first loan at read "+std::to_string(firstLoan)+", "+std::to_string(wrong)+" wrong"+ways);
    }
    unlink(f.path.c_str());
}
// (the fixed times are 13 times what the forecast tells, so it waits for longer than a card would make it)
// (a loop that queues a training step before each read: the caller's stream is busy as every read begins, and done as it ends. The first of them that finds work there makes the
// stream that times it, and tells the forecast nothing)
static void behind(){
    const File f = make(std::string(16, 'z'), "behind");
    // (30 ms: a read told to have taken 61 teaches the forecast its own time only where the work took less than about 40 of them, which a step of 40 does on some machines and on others not)
    for(const double work : {30., 200.}){
        fresh(1);
        void* s = nullptr;
        cuStreamCreate(&s, 1);
        fake_free(60*MiB);
        Lends l;
        int madeAt = 0, made = 0, firstLoan = 0, loanDue = 0, wrong = 0, timers = 0;
        Due due;
        std::string ways, all;
        // (each try counts with what it took, which on a busy machine is more: then the start waits for more reads)
        const int most = work < 100 ? 600 : 40;
        int reads = most;
        for(int i = 1; i <= reads; i++){
            fake_kernel(s, work, 0, 0, 0);
            if(i <= 4) fake_log(1);
            const Did d = read(f, &l, fixed, s);
            if(i <= 4){ timers += (int)calls()["cuStreamCreate"]; fake_log(0); }
            wrong += !d.ok;
            if(l.backs && !firstLoan) firstLoan = i;
            // (due: the first read after the start that is told faster with a block. On a busy machine a read can come so late to its question that it is not)
            if(madeAt && !loanDue && (l.backs || d.has("| borrow: "))) loanDue = i;
            if(i == 1 || d.start() == "started" || i == reads) ways += "\n     "+std::to_string(i)+": "+d.line;
            all += std::to_string(i)+": "+d.line;
            if(firstLoan && i == firstLoan + 9) reads = i;
            due.saw(d);
            if(!madeAt && d.start() == "started") madeAt = i;
            made += d.start() == "started";
        }
        // (for a look by hand)
        if(std::getenv("LATE_LINES")) std::printf("%s", all.c_str());
        const std::string says = "behind steps of "+std::to_string((int)work)+" ms: started "+std::to_string(made)+" times, as read "+std::to_string(madeAt)+" ended ("+due.says()+"), the first loan at read "+
                                 std::to_string(firstLoan)+", "+std::to_string(l.looks)+" looks, "+std::to_string(timers)+" streams made by the first four reads"+ways;
        // (behind 200 ms the way by the CPU hides behind the step: a block wins nothing, and nothing is tried)
        if(work < 100) check(!wrong && made == 1 && due.judged() && !due.otherwise && firstLoan && firstLoan == loanDue && firstLoan <= madeAt + 4 && l.asked == l.backs && !l.out, says);
        else check(!wrong && !made && !l.looks && !l.asked && due.judged() && due.lost < 1 && due.spent > 2300, says);
    }
    {
        // (work of the program's on another stream, longer than all these reads: the read that starts nvCOMP must not wait for it, so what the start copies to the GPU comes from
        // pinned memory. By what is still queued as that read ends, not by how long it took)
        fresh(1);
        void* s = nullptr;
        void* other = nullptr;
        cuStreamCreate(&s, 1);
        cuStreamCreate(&other, 1);
        fake_free(60*MiB);
        Lends l;
        int wrong = 0, madeAt = 0;
        fake_kernel(other, 60000, 0, 0, 0);
        long pageable = 0;
        bool goesOn = false;
        double ms = 0;
        for(int i = 1; i <= 600 && !madeAt; i++){
            fake_pageable();
            const Did d = read(f, &l, fixed, s);
            wrong += !d.ok;
            if(d.start() == "started"){ madeAt = i; pageable = fake_pageable(); goesOn = cuStreamQuery(other) == 600; ms = d.ms; }
        }
        check(!wrong && madeAt && !pageable && goesOn, "behind, 60 s of work on another stream: started as read "+std::to_string(madeAt)+" ended, "+std::to_string(ms)+" ms, which "+(goesOn ? "goes on" : "has ended")+", "+
              std::to_string(pageable)+" copies from memory that is not pinned");
    }
    unlink(f.path.c_str());
}
static void never(){
    const File f = make(std::string(16, 'z'), "never");
    // (each program of 40 reads: the driver's calls of those that ask nothing are those of a read without a lender)
    struct Case { const char* name; std::string hooks; const char* strict; bool same; };
    const std::string base1 = "shortread:1,fixzero:61,fixlent:30";
    for(const Case &k : std::vector<Case>{{"CPPTIFF_GPU_LEND=0", "borrow:0,"+base1, "0", true}, {"CPPTIFF_GPU_LEND=1", "borrow:1,"+base1, "0", false}, {"CPPTIFF_GPU_STRICT=1", on+"fixzero:61,fixlent:30", "1", false}, {"the forecast says as with 0", on+base1+",sayslend:0", "0", true},
                                          {"switched off for tests", on+base1+",latestart:0", "0", false}, {"modules loaded eagerly", on+base1, "0", false}}){
        fake_lazy(k.name[0] != 'm');
        setenv("CPPTIFF_GPU_STRICT", k.strict, 1);
        int wrong = 0, made = 0, looks = 0;
        std::string more, error;
        Calls none;
        for(const bool lender : {false, true}){
            fresh(1);
            fake_free(k.strict[0] == '1' ? 120*MiB : 60*MiB);
            Lends l;
            for(int i = 0; i < 40; i++){
                fake_log(1);
                const Did d = read(f, lender ? &l : nullptr, lender ? k.hooks : k.strict[0] == '1' ? "" : "shortread:1");
                if(!d.ok && error.empty()) error = "; "+d.err;
                const Calls c = calls();
                fake_log(0);
                wrong += !d.ok;
                made += lender && (d.start() == "started" || (k.strict[0] == '0' && fake_started()));
                if(!lender && i == 5) none = c;
                if(lender && i >= 5 && k.same && more.empty()) more = differ(c, none);
            }
            looks += l.looks;
        }
        check(!wrong && !made && !looks && (more.empty() || more == "1 cuEventCreate"), std::string("never, ")+k.name+": "+std::to_string(made)+" reads after a start, "+std::to_string(looks)+" looks, "+std::to_string(wrong)+" wrong"+error+(k.same ? ", more calls: "+more : ""));
    }
    fake_lazy(1);
    setenv("CPPTIFF_GPU_STRICT", "0", 1);
    // (the account met, and then: the stream busy, a capture on it, the GPU busy with other work: no start; one as soon as that is over for two reads)
    for(const char* what : {"the stream busy", "a capture on another stream", "the GPU busy with other work"}){
        fresh(1);
        void *s = nullptr, *other = nullptr, *graph = nullptr;
        cuStreamCreate(&s, 1);
        cuStreamCreate(&other, 1);
        fake_free(60*MiB);
        Lends l;
        int early = 0, wrong = 0, late = 0, looks = 0, whole = 1;
        std::string why, line;
        for(int i = 0; i < 6; i++){
            // (queued there while the read is under way)
            if(what[4] == 's') l.onLook = [s]{ fake_kernel(s, 50, 0, 0, 0); };
            if(what[0] == 'a') cuStreamBeginCapture_v2(other, 0);
            if(what[4] == 'G') fake_copybusy(8);
            const Did d = read(f, &l, yes+"fixzero:3000,fixlent:30", s);
            if(what[0] == 'a'){ cuStreamEndCapture(other, &graph); whole = whole && graph; }
            wrong += !d.ok;
            // (a capture of another stream: the start is made in the relaxed mode, and leaves it whole)
            early += fake_started() && what[0] != 'a';
            why = d.start();
            cuStreamSynchronize(s);
            if(i == 5) looks = l.looks;
        }
        fake_copybusy(0);
        l.onLook = nullptr;
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        for(int i = 1; i <= 3; i++){ const Did d = read(f, &l, yes+"fixzero:3000,fixlent:30", s); wrong += !d.ok; if(d.start() == "started" && !late) late = i; line = d.line; }
        if(what[0] == 'a') late = fake_started() ? 2 : 0;
        check(!wrong && !early && whole && late == 2, std::string("never, ")+what+": started in "+std::to_string(early)+" of 6 reads ("+why+", "+std::to_string(looks)+" looks), then as read "+std::to_string(late)+" ended, the capture "+(whole ? "whole" : "spoiled")+"; "+line);
    }
    // (nothing before its turn: with too little time spent in such reads, with the forecast's answer "as with 0", and with a pool too small for a block and the start, 40 reads call the
    // driver as they do with the start switched off; with the pool too small they are asked for by looks beside that)
    for(const char* what : {"too little time spent", "the forecast says as with 0", "the pool too small"}){
        const std::string hooks = on+"shortread:1,"+(what[4] == 'l' ? "fixzero:20,fixlent:5" : what[4] == 'f' ? "sayslend:0,fixzero:3000,fixlent:30" : "fixzero:3000,fixlent:30");
        Calls by[2][40];
        Calls all[2][40];
        int most = 0;
        std::string which, clock;
        int wrong = 0, made = 0, looks[2] = {0, 0}, asked = 0, others = 0;
        std::string more;
        for(const int arm : {0, 1}){
            fresh(1);
            fake_free(60*MiB);
            Lends l;
            if(what[4] == 'p') l.idle = {4};
            for(int i = 0; i < 40; i++){
                fake_log(1);
                fake_names(1);
                const Did d = read(f, &l, hooks+(arm ? "" : ",latestart:0"));
                all[arm][i] = named();
                fake_names(0);
                by[arm][i] = calls();
                fake_log(0);
                wrong += !d.ok;
            }
            made += fake_started();
            looks[arm] = l.looks;
            asked += l.asked;
        }
        // (and all their calls, one by one by their names)
        // (but for one thing: the account needs the forecast, which asks the card's clock and units once a context. Two calls, by their name, in the first read that asks: the second
        // here, whose first took 3 s; none where too little time is spent)
        for(int i = 0; i < 40; i++){ const std::string x = differ(all[1][i], all[0][i]); if(i == 1 && what[4] != 'l' && x == "2 cuDeviceGetAttribute") clock = ", the card's clock and units asked in read 2"; else if(!x.empty() && most++ < 3) which += "; read "+std::to_string(i + 1)+": "+x; }
        for(int i = 0; i < 40; i++){ const std::string x = differ(by[1][i], by[0][i]); if(!x.empty() && others++ < 3) more += "; read "+std::to_string(i + 1)+": "+x; }
        check(!wrong && !made && !others && looks[0] <= looks[1] && (what[4] == 'p') == (looks[1] > looks[0]) && (what[4] == 'p' || (!looks[1] && !most)),
              std::string("never, ")+what+": "+std::to_string(made)+" started, "+std::to_string(looks[1])+" looks, "+std::to_string(looks[0])+" without, "+std::to_string(asked)+" asked, "+std::to_string(wrong)+" wrong, "+
              std::to_string(others)+" reads that call the driver otherwise, "+std::to_string(most)+" with more or fewer calls by name, cuEventQuery left out"+clock+which+more);
    }
    // (a capture on the caller's stream itself: a read there fails, as without a lender)
    unlink(f.path.c_str());
}
// (until the time spent in such reads could allow a start, but for five reads, a read does what it does with the start switched off: the same calls, counted by name, and no stream
// for the program's work, which is under way as each begins. Then it asks, and the start comes. Reads of 61 ms: the first 20 are too early, 1220 and five times 61 being 1525 ms)
static void early(){
    const File f = make(std::string(16, 'z'), "early"), small = make("zz", "small");
    // (what only a process's first read does: here)
    fresh(1);
    if(!read(small, nullptr, "").ok) check(false, "early, the first read");
    for(const bool behind : {false, true}){
        std::vector<Calls> all[2];
        int wrong = 0, madeAt = 0, firstAsk = 0, streams = 0, looks = 0;
        double spent = 0;
        for(const int arm : {0, 1}){
            fresh(1);
            void* s = nullptr;
            if(behind) cuStreamCreate(&s, 1);
            fake_free(60*MiB);
            Lends l;
            // (the look for a free GPU goes by a few ms of the clock: beside other programs it may be in vain more often than 60 reads are enough for. Then for a minute more)
            const auto from = std::chrono::steady_clock::now();
            for(int i = 1; !madeAt && (i <= (arm ? 60 : 30) || (arm && std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count() < 60)); i++){
                if(i > 60) std::this_thread::sleep_for(std::chrono::milliseconds(20));
                if(behind) fake_kernel(s, 30, 0, 0, 0);
                fake_log(1);
                fake_names(1);
                const Did d = read(f, &l, fixed+(arm ? "" : ",latestart:0"), s);
                all[arm].push_back(named());
                fake_names(0);
                fake_log(0);
                wrong += !d.ok;
                if(arm && i <= 20){ streams += (int)all[1].back()["cuStreamCreate"] - (int)all[0][(size_t)i - 1]["cuStreamCreate"]; looks += l.looks; }
                if(arm && !firstAsk && !d.has("lending: nvCOMP has not started")) firstAsk = i;
                if(i == 20) spent = d.number(" of ");
                if(d.start() == "started") madeAt = i;
            }
        }
        int others = 0;
        std::string which;
        for(size_t i = 0; i < 20; i++){ const std::string x = differ(all[1][i], all[0][i]); if(!x.empty() && others++ < 3) which += "; read "+std::to_string(i + 1)+": "+x; }
        std::string after;
        for(size_t i = 20; i < 26 && i < all[1].size(); i++){ const std::string x = differ(all[1][i], all[0][i]); after += "; read "+std::to_string(i + 1)+": "+(x.empty() ? "none" : x); }
        check(!wrong && !others && !streams && !looks && std::fabs(spent - 20*61) < 0.01 && madeAt >= 25,
              std::string("early, ")+(behind ? "behind steps of 30 ms" : "an empty stream")+": "+std::to_string(others)+" of the first 20 reads call the driver otherwise than with the start switched off"+which+", "+std::to_string(streams)+" streams more, "+
              std::to_string(looks)+" looks, "+std::to_string(spent)+" ms counted; the first that says something else: read "+std::to_string(firstAsk)+", started as read "+std::to_string(madeAt)+" ended; calls more in the next ones"+after);
    }
    {
        // (reads of two sizes, the small ones slower for their bytes: early ones count with their bytes at the least time a byte. 60 ms for 16 MiB, 60 for 2: 67.5 a pair)
        fresh(1);
        fake_free(60*MiB);
        Lends l;
        int wrong = 0;
        double spent = 0;
        for(int i = 0; i < 6; i++){ const Did d = read(i % 2 ? small : f, &l, on+"shortread:1,fixzero:60,fixlent:30"); wrong += !d.ok; spent = d.number(" of "); }
        check(!wrong && std::fabs(spent - 202.5) < 0.01, "early, reads of two sizes: "+std::to_string(spent)+" ms counted after 3 of each, "+std::to_string(wrong)+" wrong");
    }
    unlink(f.path.c_str());
    unlink(small.path.c_str());
}
static void room(){
    const File f = make(std::string(16, 'z'), "room"), stored = make(std::string(16, 'u'), "stored");
    const std::string hooks = yes+"fixzero:3000,fixlent:30";
    const auto starts = [&](const int sign, const uint64_t freeB, const std::vector<uint64_t> &idle, const bool stand, std::string &why, uint64_t &want){
        fresh(sign);
        if(stand){ fake_free(100*MiB); if(!read(stored, nullptr, "").ok) why = "wrong"; gpuReleaseTiffBuffers(); }
        fake_free(freeB);
        Lends l;
        l.idle = idle;
        bool made = false;
        for(int i = 0; i < 4 && !made; i++){ const Did d = read(f, &l, hooks); if(!d.ok) why = "wrong "+d.err; made = d.start() == "started"; if(!made) why = d.start(); std::this_thread::sleep_for(std::chrono::milliseconds(30)); }
        want = l.looked.empty() ? 0 : l.looked[0];
        return made;
    };
    for(const int sign : {0, 1}){
        std::string why;
        uint64_t want = 0;
        // (free: 4 MiB, and the module's share where it is not there)
        const uint64_t need = (sign ? 4 : 44)*MiB;
        // (what the library holds and frees or keeps counts beside what is free: none here, reads by the CPU)
        std::string least;
        bool no = false, is = false;
        fresh(sign);
        no = !starts(sign, need + 2*MiB - MiB - 2*MiB, {512}, false, why, want);
        is = starts(sign, need + 4*MiB, {512}, false, least, want);
        check(no && is, "room, sign "+std::to_string(sign)+": "+std::to_string(need/MiB)+" MiB: 1 MiB less, not started ("+why+"); 4 MiB more, started "+std::to_string(is)+" ("+least+")");
        // (idle, in one pool: the block's bytes and 4 MiB, or 16 and the share)
        const uint64_t keep = sign ? 4 : 56, offer = want/MiB;
        std::string w1, w2, w3;
        uint64_t n1, n2, n3;
        // (every offer but the first is smaller: the least of them is what the memory must hold)
        const bool all = starts(sign, 60*MiB, {offer}, false, w1, n1), split = starts(sign, 60*MiB, {offer/2, offer/2}, false, w2, n2), little = starts(sign, 60*MiB, {keep}, false, w3, n3);
        check(all && !little && n1 == want, "room, sign "+std::to_string(sign)+": idle "+std::to_string(offer)+" MiB, the block and "+std::to_string(keep)+", started "+std::to_string(all)+"; in two pools of half "+std::to_string(split)+" ("+w2+"); "+std::to_string(keep)+" alone "+std::to_string(little)+" ("+w3+")");
        std::string w4;
        uint64_t n4;
        const bool stands = starts(sign, need + 8*MiB, {512}, true, w4, n4);
        check(!stands, "room, sign "+std::to_string(sign)+": a read before took buffers that would not fit beside the start: started "+std::to_string(stands)+" ("+w4+")");
    }
    unlink(f.path.c_str());
    unlink(stored.path.c_str());
}
// (CPPTIFF_GPU_PROFILE's short line: the start, in the read that made it alone; that it could not be made, once a process)
static void says(){
    const File f = make(std::string(16, 'z'), "says");
    const char* const yesWords = "started nvCOMP for later reads in ", * const noWords = "could not start nvCOMP for later reads: ";
    const auto short1 = [](const Did &d){ const size_t at = d.line.find("cpptiff GPU memory: "); return at == std::string::npos ? std::string("none") : d.line.substr(at, d.line.find('\n', at) - at); };
    for(const char* const profile : {"", "1"}) for(const bool zero : {true, false}){
        setenv("CPPTIFF_GPU_PROFILE", profile, 1);
        fresh(1);
        fake_startms(20);
        fake_free(60*MiB);
        Lends l;
        int wrong = 0, words = 0, elsewhere = 0, no = 0;
        double ms = -1;
        std::string line = "none";
        // (until ten reads after the start, which each try puts off by 50 times what it took)
        for(int i = 0, last = zero ? 40 : 600; i < last; i++){
            const Did d = read(f, &l, zero ? "borrow:0,shortread:1,fixzero:61,fixlent:30" : fixed);
            if(!zero && d.start() == "started") last = i + 11;
            wrong += !d.ok;
            no += d.has(noWords);
            if(!d.has(yesWords)) continue;
            words++;
            elsewhere += d.start() != "started" || short1(d).find(yesWords) == std::string::npos;
            ms = d.number(yesWords); line = short1(d);
        }
        const bool there = !zero && *profile;
        check(!wrong && !no && !elsewhere && words == there && (!there || (ms >= 20 && ms < 1000)), std::string("says, ")+(zero ? "CPPTIFF_GPU_LEND=0" : "nothing set")+(*profile ? "" : ", no profile")+": the start said "+std::to_string(words)+" times: "+line);
    }
    {
        // (the driver refuses the piece that shows the room: tried more than once)
        fresh(1);
        fake_free(14*MiB);
        fake_piece(1);
        Lends l;
        int wrong = 0, yes1 = 0, words = 0, tries = 0;
        std::string line = "none";
        for(int i = 0; i < 12; i++){
            const Did d = read(f, &l, yes+"fixzero:3000,fixlent:30");
            wrong += !d.ok; yes1 += d.has(yesWords); tries += d.start() == "too little GPU memory is free" || d.start() == "the driver refused the memory";
            if(d.has(noWords)){ words++; line = short1(d); }
        }
        fake_piece(0);
        check(!wrong && !yes1 && words == 1 && tries > 1 && line.find(noWords) != std::string::npos, "says, a start refused "+std::to_string(tries)+" times: said "+std::to_string(words)+" times: "+line);
    }
    setenv("CPPTIFF_GPU_PROFILE", "0", 1);
    unlink(f.path.c_str());
}
static void others(){
    const File f = make(std::string(16, 'z'), "others");
    const std::string hooks = yes+"fixzero:3000,fixlent:30";
    {
        // (nvCOMP's own start fails, as it may once: the read's values are right all the same, and so are later ones)
        fresh(1);
        fake_free(60*MiB);
        fake_refusestart(1);
        Lends l;
        int wrong = 0, made = 0;
        std::string why;
        long left = 0;
        for(int i = 0; i < 6; i++){ const Did d = read(f, &l, hooks); wrong += !d.ok; made += d.start() == "started"; left += startWork(); why += " "+d.start()+";"; }
        // (nothing of a start that failed stays taken: no later read would let go of it)
        check(!wrong && !made && !left && why.find(" nvCOMP could not start;") != std::string::npos, "others, nvCOMP's start fails: "+std::to_string(wrong)+" wrong, "+std::to_string(made)+" started, its memory still there after "+std::to_string(left)+" of 6 reads:"+why);
    }
    {
        // (the driver refuses the piece of memory that shows the room to be there: tried again, and made once it is there)
        fresh(1);
        // (so little that the room is looked for by such a piece)
        fake_free(14*MiB);
        fake_piece(1);
        Lends l;
        std::string why;
        int wrong = 0, early = 0, at = 0;
        for(int i = 0; i < 2; i++){ const Did d = read(f, &l, hooks); wrong += !d.ok; early += fake_started(); why = d.start(); }
        fake_piece(0);
        for(int i = 1; i <= 3; i++){ const Did d = read(f, &l, hooks); wrong += !d.ok; if(!at && fake_started()) at = i; }
        check(!wrong && at && at <= 2, "others, the driver without a piece of that size: "+std::to_string(early)+" started ("+why+"), then as read "+std::to_string(at)+" ended");
    }
    {
        // (looks in vain, each 5 ms long: the next one waits as after any question in vain, 50 times as long, and longer after each)
        fresh(1);
        fake_free(60*MiB);
        Lends l;
        l.idle = {8};
        std::vector<std::chrono::steady_clock::time_point> at;
        l.onLook = [&]{ at.push_back(std::chrono::steady_clock::now()); std::this_thread::sleep_for(std::chrono::milliseconds(5)); };
        int wrong = 0;
        const auto from = std::chrono::steady_clock::now();
        while(at.size() < 3 && std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count() < 20) wrong += !read(f, &l, hooks).ok;
        double least = 1e9;
        for(size_t i = 1; i < at.size(); i++) least = std::min(least, 1e3*std::chrono::duration<double>(at[i] - at[i - 1]).count());
        check(!wrong && at.size() == 3 && least >= 250 && !fake_started() && !l.asked, "others, looks in vain: "+std::to_string(at.size())+" looks, the shortest time between two "+std::to_string(least)+" ms, "+std::to_string(l.asked)+" blocks asked for");
    }
    {
        // (a new context: its account is empty)
        fresh(1);
        fake_free(60*MiB);
        Lends l;
        double spent = 0, first = 0;
        for(int i = 0; i < 3; i++) spent = read(f, &l, on+"shortread:1,fixzero:61,fixlent:30").number(" of ");
        fresh(1);
        fake_free(60*MiB);
        first = read(f, &l, on+"shortread:1,fixzero:61,fixlent:30").number(" of ");
        check(spent > 180 && spent < 190 && first > 60 && first < 62, "others, the account: "+std::to_string(spent)+" ms after 3 reads, "+std::to_string(first)+" after the first in a new context");
    }
    {
        // (4 threads at once: one start)
        fresh(1);
        fake_free(4096*MiB);
        fake_startms(60);
        setenv("CPPTIFF_GPU_TEST_FAIL", ("lendsays:0,countcold:1,waits:0,"+hooks).c_str(), 1);
        said();
        std::atomic<int> wrong{0};
        std::mutex whyM;
        std::string whyWrong;
        std::vector<Ptr> to(4);
        for(auto &p : to) cuMemAlloc_v2(&p, f.bytes());
        fake_free(60*MiB);
        std::vector<std::thread> all;
        for(int k = 0; k < 4; k++) all.emplace_back([&, k]{
            cuCtxSetCurrent(ctx);
            void* s = nullptr;
            cuStreamCreate(&s, 1);
            for(int i = 0; i < 6; i++){
                Lends l;
                l.gives = false;
                S sc;
                sc.lender = &l;
                std::string err;
                const uint8_t r = gpuReadTiff({GpuTiffRead{f.path, {}, (void*)(uintptr_t)to[(size_t)k]}}, false, s, 2, err, &sc);
                cuStreamSynchronize(s);
                if(r){ std::lock_guard<std::mutex> g(whyM); if(whyWrong.empty()) whyWrong = "; "+err; }
                wrong += r || std::memcmp((const void*)(uintptr_t)to[(size_t)k], f.values.data(), f.bytes());
            }
        });
        for(auto &t : all) t.join();
        // (alone again, where a start needs no other call under way)
        for(int i = 0; i < 3; i++){ Lends l; l.gives = false; const Did d = read(f, &l, hooks); wrong += !d.ok; }
        const std::string lines = said();
        check(!wrong && fake_started(), "others, 4 threads: "+std::to_string((int)wrong)+" wrong, started "+std::to_string(fake_started())+whyWrong);
    }
    {
        // (one other call, of another thread, that comes in after the read has begun and is under way as it ends: no start beside it, though the count finds one call only. When it must come
        // in depends on the machine, so it does after 0.5 to 7.5 ms in turn, until three reads have met it. Alone again, the next reads start it)
        fresh(1);
        fake_free(4096*MiB);
        Ptr to = 0;
        cuMemAlloc_v2(&to, f.bytes());
        fake_free(60*MiB);
        void *s = nullptr, *other = nullptr;
        cuStreamCreate(&s, 1); cuStreamCreate(&other, 1);
        fake_kernel(other, 0.01, 0, 0, 0);
        std::atomic<int> wrong{0};
        int kept = 0, beside = 0, alone = 0;
        std::string ways;
        Lends l;
        int reads = 0;
        while(reads < 100 && kept < 3 && !fake_started()){
            const int i = reads++;
            std::atomic<bool> ended{false};
            std::thread b([&]{
                cuCtxSetCurrent(ctx);
                std::this_thread::sleep_for(std::chrono::microseconds(500 + 500*(i%15)));
                fake_kernel(other, 80, 0, 0, 0);
                std::string err;
                wrong += gpuReadTiff({GpuTiffRead{f.path, {}, (void*)(uintptr_t)to}}, false, other, 1, err, nullptr) != 0;
                ended = true;
            });
            const Did d = read(f, &l, yes+"fixzero:3000,fixlent:30", s);
            const bool under = !ended;
            b.join();
            wrong += !d.ok;
            kept += d.start() == "another call is under way";
            beside += under && d.start() == "started";
            ways += " "+d.start()+",";
        }
        for(int i = 1; i <= 4 && !fake_started(); i++){ const Did d = read(f, &l, yes+"fixzero:3000,fixlent:30", s); wrong += !d.ok; alone = i; }
        check(!wrong && !beside && kept && fake_started() == 1, "others, one other call: "+std::to_string((int)wrong)+" wrong, "+std::to_string(beside)+" starts beside it, "+std::to_string(kept)+" of "+std::to_string(reads)+" reads kept from it by that call, started by read "+
              std::to_string(alone)+" after it, alone:"+ways);
    }
    unlink(f.path.c_str());
}

int main(int argc, char** argv){
    dir = argc > 1 ? argv[1] : ".";
    struct Group { const char* name; void (*run)(); int checks; };
    const std::vector<Group> all{{"mark0", mark0, 12}, {"mark1", mark1, 12}, {"when", when, 3}, {"looks", looks, 2}, {"behind", behind, 3}, {"early", early, 3}, {"never", never, 12}, {"room", room, 6}, {"others", others, 6}, {"says", says, 5}};
    if(argc > 3 && !std::strcmp(argv[2], "in")){
        omp_set_num_threads(2);
        for(auto &x : all) if(!std::strcmp(x.name, argv[3])){
            if(cuInit(0) || cuDevicePrimaryCtxRetain(&ctx, 0) || cuCtxSetCurrent(ctx)){ std::printf("FAIL no stand-in\n"); return 1; }
            errPath = dir+"/late_"+std::string(x.name)+".txt";
            errTo = open(errPath.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_APPEND, 0600);
            const int was = dup(2);
            dup2(errTo, 2);
            fake_lazy(1);
            x.run();
            if(checks != x.checks) check(false, std::string(x.name)+": "+std::to_string(checks)+" checks made, not "+std::to_string(x.checks));
            dup2(was, 2);
            unlink(errPath.c_str());
            std::fflush(stdout);
            _exit(failures ? 1 : 0);
        }
        return 2;
    }
    std::string bad;
    int ran = 0;
    // (all of them, or those named)
    for(auto &x : all) if(argc < 3 || std::any_of(argv + 2, argv + argc, [&](const char* n){ return !std::strcmp(x.name, n); })){
        ran++;
        // (mark0 and mark1 take 5 to 8 minutes each where four tests share four CPUs, and more on a slow machine)
        const int st = std::system(("timeout 1200 '"+std::string(argv[0])+"' '"+dir+"' in "+x.name).c_str());
        if(st) bad += std::string(" ")+x.name+" ("+std::to_string(WIFEXITED(st) ? WEXITSTATUS(st) : -st)+")";
    }
    if(!ran || (argc > 2 && ran != argc - 2)) bad += " no such checks";
    std::printf("nvCOMP started so that reads can borrow, %d groups: %s%s\n", ran, bad.empty() ? "all checks passed" : "FAILED:", bad.c_str());
    return bad.empty() ? 0 : 1;
}
