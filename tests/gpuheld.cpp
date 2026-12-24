// What the library's GPU reads hold once they have ended, borrowing or not, without a GPU: tests/fakecuda.cpp stands in for the
// driver (device memory is host memory with a limit; the reads' kernels run on the CPU) and tests/fakenvcomp6.cpp for nvCOMP, its
// start's memory with it. A program that lets its reads borrow idle memory where they are short (points 13 and 14 of
// GpuTiffScratch, as the Python wrapper does with CPPTIFF_GPU_LEND not set) must find as much free after each of its calls as with
// reads that borrow nothing, whatever it did before: else a request of its own is refused that would have been served. Usage:
// gpuHeldTest <folder> [fine | refused | <first program> <programs> [<MiB>]] (fine: H5 at every half MiB of free memory; refused: H7 alone; MiB: so many pinned
// for each page of 2 MiB that the driver takes for them, in every program, 1024 as GPUs do or 0 for no such page, where each program has its own number else);
// needs the environment that CMakeLists.txt gives its test.
//   H1 programs seen refused, and others whose calls would part the two if a cause mended came back
//   H2 a read short of GPU memory takes some for good only where it starts nvCOMP, as one does whose strips the GPU decodes clearly
//      sooner than its CPUs: a new process with little free, with few CPUs and with more
//   H3 programs made at random of reads (zstd, LZW, uncompressed; one file or two; one thread or two; CPPTIFF_GPU_STRICT), writes,
//      releases and reads whose GPU work does not end in time, the device's free memory and the program's idle blocks changing:
//      after every call the driver reports as much GPU memory free borrowing as not, counted in its pages of 2 MiB, those it takes for
//      pinned memory among them (fake_tables), as much pinned memory is held, to the byte, and the values are right (but for the calls after a
//      borrowing read whose work was left running: see endsShort; and for the call itself where a read was told it is short, borrowed
//      nothing and was left running: see onlyReplaced and onlyItsPart, and until they hold the same again after the latter). What parted the two so far comes often: memory for just the parts that a file needs, a read at ease before a short one, zstd after others
//   H5 first reads of a process at many amounts of free memory, with idle memory and without: as much held and pinned as by one that does
//      not ask
//   H6 the pinned buffers of strips bigger than a part stay for the next read, up to CPPTIFF_GPU_KEEP_MB
//   H7 pinned memory refused by the driver: the read right, and no difference either
//   H8 the work of a timed-out read that goes on while the next call is refused: see onlyReplaced
//   H9 a read left running with its part's buffers, where the other stopped before it made any: see onlyItsPart
//   H4 in none of them memory is freed that is not allocated: a context reset between two programs takes all with it
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <omp.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "oldquestion.h"
#include "gpu/gpucommon.h"
#include "gpuwritetiff.h"
#include "parallelwritetiff.h"
#include "helperfunctions.h"
#include "tiffio.h"
typedef unsigned long long Ptr;
// The steady clock of this process, the library's too: what a call does can depend on whether the last look at nvCOMP's start was less
// than a second ago, which on a busy machine it was in one of the two programs compared and not in the other. So each call begins at
// the time the last one began (soon) or 10 s after it, however long that one took
static int64_t clockShift = 0, callAt = 0;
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
static void nextCall(const bool later){
    callAt = (callAt ? callAt : realNow()) + (later ? (int64_t)10000000000 : 0);
    clockShift = callAt - realNow();
}
static const uint64_t MiB = 1 << 20, X = 1024, Y = 512, most = 200;    // (a slice: 1 MiB)
static int total_ = 0, failures = 0;
static void check(const bool ok, const std::string &what){
    total_++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}
struct File { std::string path, name; uint64_t z; };
// A call of a program: a read of one or two files (a, b), or a write (of a's size), or a release of the library's buffers. cap: what the
// program leaves of the device to the library; idle: the biggest idle block it has then; later: 10 s after the call before it, not at once;
// last (1, 2): with 3 MiB more than the library holds, whatever cap says, 1 as a read short of memory whatever buffers the library has; refuse: so many of its requests for pinned memory refused, from the
// refuseFrom-th on; still: the work of a timed-out read goes on until the call after it has returned, not just until its own return; gpuRefuse: so
// many of its first requests for the GPU's memory refused, whatever the driver reports free
struct Step { char kind; int a, b; uint64_t cap, idle; bool strict = false; int threads = 2; bool later = false; int last = 0; int refuseFrom = 0, refuse = 0; bool still = false; int gpuRefuse = 0; };
// (the GPU's buffers there are, each with its number, which no other one gets, and its bytes)
typedef std::vector<std::pair<unsigned long long, uint64_t>> Gpu;
struct Seen { uint64_t held; bool ok, borrowed, isShort, started, lost; std::string error; uint64_t tables = 0, pinned = 0; size_t free = 0; std::vector<uint64_t> buffers{}, replaced{}; uint64_t freed = 0, mappedMost = 0; Gpu before{}, told{}, after{}; long asked = 0; };
// (what is in x and not in y, both sorted, each size as often as it is there)
static std::vector<uint64_t> without(const std::vector<uint64_t> &x, const std::vector<uint64_t> &y){
    std::vector<uint64_t> d;
    std::set_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(d));
    return d;
}
int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    // (LZW reads ask for a block as zstd's do, but in every third of the programs of H3, where they borrow nothing, as without the hook: what a block
    // must leave behind is the same for both)
    bool lzwBorrows = true;
    auto lzwAsZstd = [&](const bool on){ lzwBorrows = on; hooks(on ? "lzwborrows:0" : ""); };
    lzwAsZstd(true);
    void* lib = dlopen("libcuda.so.1", RTLD_NOW);
    const char* const nv = std::getenv("CPPTIFF_NVCOMP_LIBRARY");
    void* const nvcomp = nv ? dlopen(nv, RTLD_NOW) : nullptr;
    auto fn = [&](const char* n){ void* p = lib ? dlsym(lib, n) : nullptr; return p || !nvcomp ? p : dlsym(nvcomp, n); };
    const auto setFree = (void(*)(uint64_t))fn("fake_free");
    const auto used = (uint64_t(*)())fn("fake_used");
    const auto reset = (void(*)())fn("fake_reset");
    const auto strays = (long(*)())fn("fake_strays");
    const auto tables = (void(*)(uint64_t))fn("fake_tables");
    const auto inTables = (uint64_t(*)())fn("fake_intables"), pinnedHeld = (uint64_t(*)())fn("fake_pinnedheld");
    const auto pinnedSize = (uint64_t(*)(int))fn("fake_pinnedsize");
    const auto mappedMost = (uint64_t(*)())fn("fake_mappedmost");
    const auto pinnedFreed = (uint64_t(*)())fn("fake_pinnedfreed");
    const auto hang = (void(*)(int))fn("fake_hang"), work = (void(*)(int))fn("fake_work");
    const auto start = (void(*)(size_t))fn("fake_start");
    const auto refuse = (void(*)(long, long))fn("fake_pinnedrefuse");
    const auto refuseGpu = (void(*)(long, long))fn("fake_refuse");
    const auto started = (int(*)())fn("fake_started");
    const auto queries = (long(*)())fn("fake_queries");
    const auto take = (int(*)(Ptr*, size_t))fn("cuMemAlloc_v2");
    const auto info = (int(*)(size_t*, size_t*))fn("cuMemGetInfo_v2");
    const auto retain = (int(*)(void**, int))fn("cuDevicePrimaryCtxRetain");
    const auto setCtx = (int(*)(void*))fn("cuCtxSetCurrent");
    if(!reset || !start){ std::printf("FAIL the driver found is not the stand-in, which CMakeLists.txt puts first in this test's LD_LIBRARY_PATH\n"); return 1; }
    // (no read made again on the CPU, where wrong strips would come right)
    setenv("CPPTIFF_GPU_TEST_NO_CPU", "1", 1);
    std::string why;
    if(!gpuReadTiffAvailable(why)){ std::printf("FAIL the stand-in driver was not taken: %s\n", why.c_str()); return 1; }
    void* ctx = nullptr;
    retain(&ctx, 0);
    setCtx(ctx);
    std::vector<uint16_t> v(X*Y*most);
    for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)(i%X < 300 ? (i/4 + i%13)*2654435761u >> (20 + (i >> 24)%3) : i/X);
    std::vector<File> files;
    for(const char* codec : {"zstd", "lzw", "none"}) for(const uint64_t z : {3, 20, 40, 72, 85, 130, 200}) for(const uint64_t tile : {0, 512}){
        if(tile && z != 40 && z != 130) continue;
        File f{dir+"/"+codec+std::to_string(z)+"_"+std::to_string(tile)+".tif", std::string(codec)+" "+std::to_string(z)+(tile ? " (tiles)" : ""), z};
        if(writeTiffParallelHelper(f.path.c_str(), v.data(), 16, "w", X, Y, z, 0, false, codec, 1, tile, 1)){ std::printf("FAIL no file\n"); return 1; }
        files.push_back(f);
    }
    const size_t plain = files.size();
    // (and one strip a slice, of 5, 10, 16 and 72 MiB: no part is smaller than its strip decoded, whatever is free)
    for(const char* codec : {"zstd", "lzw"}) for(const uint64_t mb : {5, 10, 16, 72}){
        const uint64_t h = mb*256, n = mb == 72 ? 2 : 40/mb+1;
        File f{dir+"/"+codec+"_strips"+std::to_string(mb)+".tif", std::string(codec)+" strips of "+std::to_string(mb), mb*n};
        TIFF* t = TIFFOpen(f.path.c_str(), "w");
        bool ok = t != nullptr;
        for(uint64_t s = 0; ok && s < n; s++){
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, 2048); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)h); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)h); TIFFSetField(t, TIFFTAG_COMPRESSION, codec[0] == 'z' ? COMPRESSION_ZSTD : COMPRESSION_LZW);
            TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            ok = TIFFWriteEncodedStrip(t, 0, v.data() + s*mb*MiB/2, (tmsize_t)(mb*MiB)) >= 0 && TIFFWriteDirectory(t);
        }
        if(t) TIFFClose(t);
        if(!ok){ std::printf("FAIL no file\n"); return 1; }
        files.push_back(f);
    }
    auto file = [&](const std::string &name){ for(size_t i = 0; i < files.size(); i++) if(files[i].name == name) return (int)i; std::printf("FAIL no %s\n", name.c_str()); std::exit(1); };
    Ptr out = 0, block = 0;
    uint64_t base = 0, startBytes = 40*MiB;
    bool values = true;
    // (a new program: a new context, its output of twice the biggest file and the memory its blocks are of)
    auto begin = [&](){
        nextCall(true);
        reset();
        work(0);
        setFree(6144*MiB);
        start(startBytes);
        if(take(&out, 2*most*MiB) || take(&block, 1024*MiB)){ std::printf("FAIL no output\n"); std::exit(1); }
        base = used();
        work(values);
    };
    auto held = [&](){ return used() - base; };
    // (the sizes of the pinned buffers there are)
    auto buffers = [&](){ std::vector<uint64_t> b; for(int i = 0; const uint64_t n = pinnedSize(i); i++) b.push_back(n); std::sort(b.begin(), b.end()); return b; };
    const auto memId = (unsigned long long(*)(int, uint64_t*))fn("fake_memid");
    auto onGpu = [&](){ Gpu b; uint64_t n = 0; for(int i = 0; const unsigned long long id = memId(i, &n); i++) b.push_back({id, n}); std::sort(b.begin(), b.end()); return b; };
    bool going = false;
    auto call = [&](const Step &q, const bool borrows){
        Seen r{0, true, false, false, false, false, ""};
        const uint64_t h = held();
        r.before = onGpu();
        nextCall(q.later);
        setFree(q.cap > h ? q.cap - h : 0);
        setenv("CPPTIFF_GPU_STRICT", q.strict ? "1" : "0", 1);
        refuse(q.refuseFrom, q.refuse);
        refuseGpu(0, q.gpuRefuse);
        queries();
        if(q.kind == 'f') gpuReleaseTiffBuffers();
        else if(q.kind == 'w')
            r.ok = !gpuWriteTiff((dir+"/w.tif").c_str(), (void*)(uintptr_t)out, X, Y, files[q.a].z, 16, 1, 1, q.b ? "lzw" : "none", "w", false, 0, nullptr, 2, r.error);
        else{
            if(!going) hang(q.kind == 'h');
            if(q.kind == 'h') setenv("CPPTIFF_GPU_TIMEOUT", "0.02", 1);
            std::vector<GpuTiffRead> reads{GpuTiffRead{files[q.a].path, {}, (void*)(uintptr_t)out}};
            if(q.b >= 0) reads.push_back(GpuTiffRead{files[q.b].path, {}, (void*)(uintptr_t)(out + most*MiB)});
            if(values) for(const int i : {q.a, q.b}) if(i >= 0) std::memset((void*)(uintptr_t)(out + (i == q.a ? 0 : most*MiB)), 1, files[i].z*MiB);
            if(values && q.a == q.b) std::memset((void*)(uintptr_t)(out + most*MiB), 1, files[q.b].z*MiB);
            if(q.last == 1) hooks(lzwBorrows ? "shortread:3,lzwborrows:0" : "shortread:3");
            auto read = [&](GpuTiffScratch* s){ return askedRead(reads, false, nullptr, q.threads, r.error, s) == 0; };
            GpuTiffScratch asks, fills;
            asks.askShort = true;
            const std::vector<uint64_t> was = buffers();
            const uint64_t freed = pinnedFreed();
            r.ok = read(borrows ? &asks : nullptr);
            r.isShort = asks.isShort;
            if(asks.isShort){
                r.told = onGpu();
                r.replaced = without(was, buffers());
                r.freed = pinnedFreed() - freed;
                fills.base = (void*)(uintptr_t)block;
                fills.bytes = std::min(q.idle, asks.needed + 8*MiB);
                fills.nothingCached = fills.fillBlock = r.borrowed = q.idle >= std::max(16*MiB, std::min(asks.least, asks.needed));
                r.ok = read(r.borrowed ? &fills : nullptr);
                // (no room for its smallest part in the block either: once more with none, as the wrapper does)
                if(!r.ok && r.borrowed && r.error.find("Not enough GPU memory") != std::string::npos) r.ok = read(nullptr);
            }
            if(q.last == 1) hooks(lzwBorrows ? "lzwborrows:0" : "");
            if(values && r.ok && (std::memcmp((void*)(uintptr_t)out, v.data(), files[q.a].z*MiB) ||
                                  (q.b >= 0 && std::memcmp((void*)(uintptr_t)(out + most*MiB), v.data(), files[q.b].z*MiB)))){ r.ok = false; r.error = "wrong values"; }
            if(q.kind == 'h'){
                if(!q.still) hang(0);
                r.lost = r.error.find("did not finish this read within CPPTIFF_GPU_TIMEOUT") != std::string::npos;
                unsetenv("CPPTIFF_GPU_TIMEOUT");
            }
        }
        if(going) hang(0);
        going = q.still;
        refuse(0, 0);
        r.asked = queries();
        r.held = held();
        r.after = onGpu();
        r.tables = inTables();
        r.mappedMost = mappedMost();
        r.pinned = pinnedHeld();
        r.buffers = buffers();
        size_t all = 0;
        info(&r.free, &all);
        r.started = started();
        return r;
    };
    auto text = [&](const Step &q){
        std::string t = q.kind == 'f' ? "release" : q.kind == 'w' ? std::string("write ")+(q.b ? "lzw " : "none ")+std::to_string(files[q.a].z) :
                        (q.kind == 'h' ? "timed-out read " : "read ")+files[q.a].name+(q.b >= 0 ? " and "+files[q.b].name : "");
        if(q.refuse) t += " (requests for pinned memory refused from "+std::to_string(q.refuseFrom)+" on: "+(q.refuse > 9 ? "all" : std::to_string(q.refuse))+")";
        return t+(q.strict ? " strict" : "")+(q.threads == 1 ? " 1 thread" : "")+(q.later ? " 10 s later" : "")+" ("+std::to_string(q.cap/MiB)+" MiB, "+std::to_string(q.idle/MiB)+" idle)";
    };
    // The same calls by both: '' where they hold as much after each, else what was seen. A read said to be short leaves nothing of the
    // GPU's memory taken but what nvCOMP's start took (and the page of the library's smallest buffers)
    // After a borrowing read whose GPU work was left running (one that failed for another reason leaves what the other's leaves) the two find
    // other amounts of memory free: a few MiB decide whether buffers of 150 MiB fit, and stay. The borrowing one borrows nothing from there
    // on, and is held against
    //   the other: what stays taken once the library has given back all it can, asked after each such call of a program that does the same
    //   up to there and then releases, is no more than 8 MiB apart;
    //   a third one, which never borrows, whose read at that place ended, and which finds as much memory free at each call since: no more than
    //   8 MiB apart after each, the driver's pages in, and in pinned memory. Each kind by itself, and not asked where the borrowing one and
    //   the other are the same: its memory with the pages and what it says is free, as the driver counts, in 2 MiB, or pinned memory to the byte. Then there
    //   is nothing to explain (the third one's read ended, so that it has not the pinned buffers which both others keep for one that did not);
    //   the other again: as much of the GPU's memory, by that count, after each read that finds too little of it in both, and after one at the
    //   end that goes as such a read; and pinned memory too after a release and one more short read.
    // endsShort: the rule before that, by which such calls were set aside up to the next short read, asked of a new program with the call's
    // cap; what it would have called different is still counted
    auto endsShort = [&](const Step &q, const bool nvStarted){
        if(q.kind != 'r') return q.kind == 'f';
        begin();
        if(nvStarted) call({'r', 0, -1, 6000*MiB, 0}, false);
        call({'f', 0, -1, 0, 0}, false);
        const Seen s = call(q, false);
        return s.held - s.tables <= 2*MiB+(s.started ? startBytes : 0);
    };
    uint64_t steps = 0, borrowed = 0, wrong = 0, worst = 0, failed = 0;
    // (the calls after such a read, the programs they come from, and how far from the third program and in what stays at most; of the calls
    // those that parted the two, by how much at most. old: the calls the rule before set aside, and those it would have called a difference)
    struct Aside { uint64_t calls, programs, both, even, pinnedEven, off, pinnedOff, stays, pinnedStays, parted, held, pinned, old, oldParted; std::string flagged, shown; uint64_t pages = 0, pagesMost = 0; };
    Aside aside{};
    // A read told that it is short frees the pinned buffers which its bigger ones replace as it ends. Where it borrows nothing it is made
    // again. If that one's GPU work is left running, and that of the one read of a program that does not ask, the latter holds the replaced
    // buffers still, until the first call after that work has ended: here the next one (but in H8). For the timed-out call alone the borrowing program
    // may then hold less pinned memory: by just the buffers and bytes that its told read freed, as the stand-in counts them. Any other
    // amount, more pinned memory, another amount of the GPU's memory (pages and what is free too), or any difference after the next call: no
    auto onlyReplaced = [](const Seen &a, const Seen &b){
        return b.isShort && !b.borrowed && b.lost && a.lost && a.held == b.held && a.tables == b.tables && a.free == b.free && without(b.buffers, a.buffers).empty() &&
               without(a.buffers, b.buffers) == b.replaced && a.pinned - b.pinned == b.freed;
    };
    // Where the other still had a replaced pinned buffer to free, it can have stopped before that: a free waits for what the library has on a
    // slot's stream beside its parts, for as long as a read waits for the GPU, see CallSlots in gpucommon.h. It has then made no GPU buffer in the
    // call, and the borrowing program, whose told read freed the pinned one, those of the part it waited for: they are its set aside slot's until
    // the first call after that work has ended. After the timed-out call the borrowing program may then hold more of the GPU's memory: by just
    // the buffers its second read made, at most one slot's four, all else the same; and in at most one program of 200. The next call finds that much
    // less free than the other's does, frees them in its course, for which it asks again how much is free (up to three times more), and may make and keep
    // others than the other's: so what the two hold is compared again from the first call on after which it is the same, which the short read (of the
    // GPU's memory) and the release that end each such program must bring. Their values, and whether each call comes right, are compared in all
    auto newOnes = [](const Gpu &x, const Gpu &was){ Gpu d; std::set_difference(x.begin(), x.end(), was.begin(), was.end(), std::back_inserter(d)); return d; };
    auto sizes = [](const Gpu &x){ std::vector<uint64_t> b; for(const auto &n : x) b.push_back(n.second); std::sort(b.begin(), b.end()); return b; };
    auto onlyItsPart = [&](const Seen &a, const Seen &b){
        const Gpu part = newOnes(b.after, b.told);
        std::vector<uint64_t> all = sizes(a.after);
        for(const auto &n : part) all.push_back(n.second);
        std::sort(all.begin(), all.end());
        return b.isShort && !b.borrowed && b.lost && a.lost && b.freed > 0 && a.pinned - b.pinned == b.freed && without(b.buffers, a.buffers).empty() &&
               without(a.buffers, b.buffers) == b.replaced && !part.empty() && part.size() <= 4 && newOnes(a.after, a.before).empty() && sizes(b.after) == all &&
               a.tables == b.tables && b.held > a.held && b.held - a.held == a.free - b.free;
    };
    // (such reads, those after which less pinned memory was held, and the most that was; those with their part's buffers, and the most those were)
    struct Twice { uint64_t reads, less, most, parts, partMost, after = 0; long asked = 0; } twice{};
    int program = 0, count = 0;
    uint64_t pageStep = 1024*MiB;
    auto differ = [&](std::vector<Step> p, const bool always) -> std::string {
        std::vector<Seen> seen[2];
        bool hung = false;
        for(const Step &q : p) hung = hung || q.kind == 'h';
        if(hung && !always) for(const int last : {1, 0, 2}){
            Step q{last ? 'r' : 'f', last ? file("lzw 72") : 0, -1, 0, 0};
            q.last = last;
            p.push_back(q);
        }
        for(const bool borrows : {false, true}){
            begin();
            for(Step &q : p){
                if(q.last) q.cap = held() + 3*MiB;
                // (at least what the library holds, that of a read which timed out too: the program leaves both the same)
                if(!borrows) q.cap = std::max(q.cap, held());
                seen[borrows].push_back(call(q, borrows));
            }
        }
        std::string found;
        bool lost = false, apart = false, apartOld = false, itsPart = false;
        uint64_t asideHere = 0;
        std::string how;
        std::vector<Seen> third(p.size(), Seen{0, true, false, false, false, false, ""});
        auto off = [](const uint64_t x, const uint64_t y){ return std::max(x, y) - std::min(x, y); };
        // (what the library cannot give back after call i, of the GPU's memory and pinned, and whether that call is a read which found too little
        // memory, by its own word: one or two parts at a time, or by the CPU)
        struct Stays { uint64_t first, second; bool isShort; };
        auto stays = [&](const size_t i, const bool borrows){
            begin();
            for(size_t j = 0; j < i; j++) call(p[j], borrows);
            const std::string log = dir+"/said.txt";
            std::fflush(stderr);
            const int was = dup(2), to = open(log.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
            dup2(to, 2);
            setenv("CPPTIFF_GPU_PROFILE", "1", 1);
            call(p[i], borrows);
            unsetenv("CPPTIFF_GPU_PROFILE");
            std::fflush(stderr);
            dup2(was, 2);
            close(was);
            close(to);
            std::string t;
            if(FILE* q = std::fopen(log.c_str(), "r")){ char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, q))) t.append(b, n); std::fclose(q); }
            const Seen s = call({'f', 0, -1, p[i].cap, 0}, false);
            return Stays{s.held, s.pinned, p[i].kind == 'r' && (t.find("short of GPU memory: one part at a time") != std::string::npos || t.find("short of GPU memory: two parts at a time") != std::string::npos || t.find("short of GPU memory: strips decoded on the host") != std::string::npos)};
        };
        for(size_t i = 0; i < p.size(); i++){
            const Seen &a = seen[0][i], &b = seen[1][i];
            if(lost && b.borrowed && found.empty()) found = "borrowed after a timeout, at "+std::to_string(i)+": "+text(p[i]);
            lost = lost || b.lost;
            steps++;
            borrowed += b.borrowed;
            failed += !a.ok;
            if(a.error == "wrong values"){ wrong++; if(found.empty()) found = "WRONG VALUES borrowing nothing, at "+std::to_string(i)+": "+text(p[i]); }
            // (a read that lacks memory may fail with strict; with work that does not end each says so)
            if(!b.ok && a.ok){ wrong++; if(found.empty()) found = "WRONG at "+std::to_string(i)+": "+text(p[i])+": "+b.error.substr(0, 200); }
            if(b.isShort && b.held - b.tables > 2*MiB+(b.started ? startBytes : 0) && found.empty() && p[i].kind == 'r') found = "after the short call "+std::to_string(i)+": "+text(p[i])+": "+std::to_string(b.held/MiB)+" MiB held";
            // (a read whose GPU work was left running holds what it had until a later call finds that work ended)
            const bool opens = b.lost && b.borrowed && !always && !apart;
            if(opens){
                apart = apartOld = true;
                begin();
                for(size_t j = 0; j < p.size(); j++){
                    const uint64_t h = j ? seen[1][j-1].held : 0;
                    Step as = p[j];
                    if(j == i) as.kind = 'r';
                    if(j > i) as.cap = held() + (p[j].last ? 3*MiB : p[j].cap > h ? p[j].cap - h : 0);
                    third[j] = call(as, false);
                }
                auto went = [](const Seen &x){ return x.lost ? "its work left running" : x.ok ? "ended" : "failed"; };
                how = "; call "+std::to_string(i)+", "+text(p[i])+", borrowing: "+went(b)+", the other: "+went(a)+", the one that never borrows: "+went(third[i]);
                if(count == 1) aside.shown += "\n       "+how.substr(2);
            }
            else if(apartOld) apartOld = !endsShort(p[i], a.started);
            const bool sameGpu = a.held == b.held && a.free == b.free, samePinned = a.pinned == b.pinned, same = sameGpu && samePinned;
            aside.old += apartOld;
            if(!same && !apartOld){
                aside.oldParted++;
                if(aside.oldParted <= 5) aside.flagged += " call "+std::to_string(i)+" of "+std::to_string(program)+" ("+std::to_string(b.held/MiB)+"/"+std::to_string(a.held/MiB)+" MiB)";
            }
            if(apart){
                const Seen &c = third[i];
                asideHere += !opens;
                std::string all = "call "+std::to_string(i)+" of "+std::to_string(program)+", "+text(p[i])+": "+std::to_string(b.held/MiB)+" MiB held after borrowing, "+std::to_string(c.held/MiB)+
                                  " by a program that never borrows with as much free, "+std::to_string(a.held/MiB)+" by the other"+(a.held == b.held ? std::string() : ", of which "+std::to_string(b.tables/MiB)+", "+std::to_string(c.tables/MiB)+" and "+std::to_string(a.tables/MiB)+" are the driver's pages, one of 2 MiB for each "+std::to_string(pageStep/MiB)+
                                  " MiB of the most pinned at once so far, "+std::to_string(b.mappedMost >> 10)+", "+std::to_string(c.mappedMost >> 10)+" and "+std::to_string(a.mappedMost >> 10)+" KiB")+"; pinned "+std::to_string(b.pinned >> 10)+", "+std::to_string(c.pinned >> 10)+" and "+std::to_string(a.pinned >> 10)+" KiB"+how;
                if(!p[i].last && p[i].kind != 'f'){
                    const auto x = stays(i, true), y = stays(i, false);
                    aside.stays = std::max(aside.stays, off(x.first, y.first));
                    aside.pinnedStays = std::max(aside.pinnedStays, off(x.second, y.second));
                    all += "; "+std::to_string(x.first/MiB)+" and "+std::to_string(y.first/MiB)+" MiB stay taken, "+std::to_string(x.second >> 10)+" and "+std::to_string(y.second >> 10)+" KiB pinned";
                    if((off(x.first, y.first) > 8*MiB || off(x.second, y.second) > 8*MiB) && found.empty()) found = "more taken than the library gives back, "+all;
                    if(!opens && x.isShort && y.isShort){
                        aside.both++;
                        // (the same but for the driver's pages for pinned memory: a difference all the same, counted by itself)
                        if(a.held != b.held && a.held - a.tables == b.held - b.tables){ aside.pages++; aside.pagesMost = std::max(aside.pagesMost, off(a.held, b.held)); }
                        if(a.held != b.held && found.empty()) found = "after a read left running, then one short of memory in both, "+all;
                    }
                }
                if(count == 1 && (!same || off(b.held, c.held) > 8*MiB || off(b.pinned, c.pinned) > 8*MiB)) aside.shown += "\n       "+all;
                if(opens) continue;
                aside.even += sameGpu;
                aside.pinnedEven += samePinned;
                if(!same){
                    aside.parted++;
                    aside.held = std::max(aside.held, off(a.held, b.held));
                    aside.pinned = std::max(aside.pinned, off(a.pinned, b.pinned));
                    const uint64_t gpu = sameGpu ? 0 : off(b.held, c.held), pinned = samePinned ? 0 : off(b.pinned, c.pinned);
                    aside.off = std::max(aside.off, gpu);
                    aside.pinnedOff = std::max(aside.pinnedOff, pinned);
                    if((gpu > 8*MiB || pinned > 8*MiB) && found.empty()) found = "after a read left running, "+all;
                }
                if(p[i].last == 1 && a.held != b.held && found.empty()) found = "after a read left running, then one short of memory, "+all;
                if(p[i].last == 2 && !same && found.empty()) found = "after a read left running, a release and a short read, "+all;
                continue;
            }
            twice.reads += b.isShort && !b.borrowed && b.lost;
            if(itsPart){
                itsPart = !same;
                twice.after += !same;
                twice.asked = std::max(twice.asked, b.asked - a.asked);
                if(a.ok != b.ok && found.empty()) found = "after a read left running with the buffers of its part, call "+std::to_string(i)+", "+text(p[i])+": "+(b.ok ? "right, where the other failed: "+a.error.substr(0, 200) : "failed: "+b.error.substr(0, 200));
                if(b.asked > a.asked + 3 && found.empty()) found = "after a read left running with the buffers of its part, call "+std::to_string(i)+", "+text(p[i])+": "+std::to_string(b.asked)+" questions for the free memory, "+std::to_string(a.asked)+" by the other";
                if(p[i].last == 1 && !sameGpu && found.empty()) found = "after a read left running with the buffers of its part, then one short of memory, call "+std::to_string(i)+": "+std::to_string(b.held/MiB)+" and "+std::to_string(a.held/MiB)+" MiB held";
                if(p[i].last == 2 && !same && found.empty()) found = "after a read left running with the buffers of its part, a release and a short read, call "+std::to_string(i)+": "+std::to_string(b.held/MiB)+" and "+std::to_string(a.held/MiB)+" MiB held, "+std::to_string(b.pinned)+" and "+std::to_string(a.pinned)+" bytes pinned";
                continue;
            }
            if(!sameGpu && onlyItsPart(a, b)){
                itsPart = true;
                twice.parts++;
                twice.partMost = std::max(twice.partMost, b.held - a.held);
                if(count == 1) aside.shown += "\n       call "+std::to_string(i)+", "+text(p[i])+", told it is short, borrowed nothing, left running with the buffers of its part, "+std::to_string((b.held - a.held)/MiB)+" MiB, where the other stopped before it made any; "+std::to_string(b.freed)+" bytes pinned freed by the told read";
                continue;
            }
            if(!samePinned && onlyReplaced(a, b)){
                twice.less++;
                twice.most = std::max(twice.most, a.pinned - b.pinned);
                if(count == 1){
                    auto list = [](const std::vector<uint64_t> &x){ std::string t; for(const uint64_t n : x) t += " "+std::to_string(n); return t; };
                    aside.shown += "\n       call "+std::to_string(i)+", "+text(p[i])+", told it is short, borrowed nothing, left running: pinned"+list(b.buffers)+", by the other"+list(a.buffers)+" bytes; replaced by the told read:"+list(b.replaced)+", "+std::to_string(b.freed)+" bytes freed";
                }
                continue;
            }
            // (with always: the call that times out holds what its GPU work may still use, each its own; those after it are compared)
            if(same || (b.lost && b.borrowed)) continue;
            if(b.held > a.held) worst = std::max(worst, b.held - a.held);
            if(!found.empty()) continue;
            found = "after call "+std::to_string(i)+" "+std::to_string(b.held/MiB)+" MiB held borrowing, "+std::to_string(a.held/MiB)+" not, "+std::to_string(b.pinned >> 10)+" KiB pinned, "+std::to_string(a.pinned >> 10)+" not"+
                    (a.tables == b.tables ? std::string() : ", "+std::to_string(b.tables/MiB)+" and "+std::to_string(a.tables/MiB)+" MiB of it the driver's pages, one of 2 MiB for each "+std::to_string(pageStep/MiB)+" MiB of the most pinned at once so far, "+
                     std::to_string(b.mappedMost >> 10)+" and "+std::to_string(a.mappedMost >> 10)+" KiB")+":";
            for(size_t j = i > 5 ? i - 5 : 0; j <= i; j++)
                found += " "+text(p[j])+(seen[1][j].borrowed ? " BORROWED" : "")+" -> "+std::to_string(seen[1][j].held/MiB)+"/"+std::to_string(seen[0][j].held/MiB)+";";
        }
        aside.calls += asideHere;
        aside.programs += asideHere > 0;
        return found;
    };
    // (what each file's parts need with plenty of memory, two in flight: asked with nvCOMP started, so that every file is said to be short)
    std::vector<uint64_t> needs;
    startBytes = 0;
    values = false;
    begin();
    call({'r', file("zstd 3"), -1, 6000*MiB, 0}, false);
    for(size_t i = 0; i < files.size(); i++){
        GpuTiffScratch asks;
        asks.askShort = true;
        std::string e;
        setFree(MiB);
        askedRead({GpuTiffRead{files[i].path, {}, (void*)(uintptr_t)out}}, false, nullptr, 2, e, &asks);
        needs.push_back(asks.isShort ? asks.needed : files[i].z*MiB);
    }
    const bool refused = argc == 3 && !std::strcmp(argv[2], "refused");
    if(argc < 4 && !refused){
        startBytes = 40*MiB;
        const int lzw = file("lzw 72"), zstd = file("zstd 200"), small = file("zstd 40"), none = file("none 130"), lzw72 = file("lzw 72"), lzw85 = file("lzw 85"), lzw130 = file("lzw 130"), lzw200 = file("lzw 200");
        // (reads: how many of the program's reads borrow)
        struct Case { const char* what; std::vector<Step> p; uint64_t reads, apart = 0; };
        for(const Case &q : {
            Case{"a short LZW read, then two with a little more room and nothing idle, then one at ease",
                 {{'r', lzw, -1, 31*MiB, 200*MiB}, {'r', lzw, -1, 143*MiB, 0}, {'r', lzw, -1, 143*MiB, 0}, {'r', lzw, -1, 287*MiB, 0}, {'r', lzw, -1, 260*MiB, 0}}, 1},
            Case{"two short LZW reads that borrow, then one with more room and nothing idle",
                 {{'r', lzw, -1, 21*MiB, 130*MiB}, {'r', lzw, -1, 21*MiB, 96*MiB}, {'r', lzw, -1, 101*MiB, 0}, {'r', lzw, -1, 101*MiB, 0}}, 2},
            Case{"short uncompressed reads, which need no GPU memory and borrow none, then a read at ease and a short LZW one",
                 {{'r', none, -1, 21*MiB, 130*MiB}, {'r', lzw200, -1, 1500*MiB, 0}, {'r', none, -1, 21*MiB, 1000*MiB}, {'r', lzw, -1, 143*MiB, 0}}, 0},
            Case{"a short zstd read that starts nvCOMP only where it borrows nothing, then uncompressed ones beside its memory",
                 {{'r', zstd, -1, 200*MiB, 1000*MiB, false, 1}, {'r', none, -1, 140*MiB, 0}, {'r', none, -1, 170*MiB, 0}, {'r', none, -1, 300*MiB, 0}}, 0},
            Case{"a read at ease whose buffers stay, then a bigger one with room only once they go, which borrows nothing",
                 {{'r', small, -1, 1500*MiB, 0}, {'r', lzw130, -1, needs[lzw130] + 10*MiB, 1000*MiB}, {'r', zstd, -1, 330*MiB, 0}}, 0},
            Case{"a short read that borrows, whose pinned buffers are bigger, then one at ease, then two that its GPU buffers hold but not the other's pinned ones",
                 {{'r', lzw200, -1, 100*MiB, 500*MiB}, {'r', lzw72, -1, 1500*MiB, 0}, {'r', lzw85, -1, 260*MiB, 0}, {'r', lzw85, -1, 260*MiB, 0}}, 1},
            Case{"a short read whose GPU work does not end in time, then others",
                 {{'r', lzw, -1, 1500*MiB, 0}, {'h', lzw200, -1, 100*MiB, 500*MiB}, {'w', file("none 20"), 0, 1500*MiB, 0}, {'r', lzw, -1, 40*MiB, 500*MiB}, {'r', lzw, -1, 143*MiB, 0}, {'r', none, -1, 300*MiB, 0}}, 1},
            // (the write finds nothing free where the read did not borrow. The LZW read after it is short: nothing may differ from there on)
            Case{"such a read, then a write that finds other amounts free, a short read, one at ease and a write",
                 {{'h', lzw130, -1, 100*MiB, 500*MiB}, {'w', small, 0, 20*MiB, 0}, {'r', lzw200, -1, 143*MiB, 0}, {'r', lzw, -1, 1500*MiB, 0}, {'w', small, 0, 1500*MiB, 0}}, 1, 1}}){
            borrowed = 0;
            aside = Aside{};
            const std::string d = differ(q.p, !q.apart);
            check(d.empty() && borrowed == q.reads && aside.parted == q.apart, std::string("H1 ")+q.what+": "+(d.empty() ? "as much held" : d)+
                  (q.apart ? " but after "+std::to_string(aside.parted)+" call" : "")+", "+std::to_string(borrowed)+" borrowed");
        }
        // (H8 the work of a timed-out read goes on while the next call is refused: what onlyReplaced allows lasts through that call, and is gone
        // with the first one after the work has ended)
        {
            const std::vector<Step> p{{'r', file("lzw 20"), -1, 1500*MiB, 0}, {'h', lzw200, -1, 100*MiB, 0}, {'r', lzw, -1, 0, 0}, {'r', lzw, -1, 1500*MiB, 0}, {'r', lzw, -1, 100*MiB, 0}};
            std::vector<Seen> seen[2];
            for(const bool borrows : {false, true}){
                begin();
                for(size_t i = 0; i < p.size(); i++){ Step q = p[i]; q.still = i == 1; seen[borrows].push_back(call(q, borrows)); }
            }
            std::string d;
            const std::string running = "still running the work of an earlier call";
            for(size_t i = 0; i < p.size(); i++){
                const Seen &a = seen[0][i], &b = seen[1][i], &timed = seen[1][1];
                const bool sameGpu = a.held == b.held && a.tables == b.tables && a.free == b.free;
                const bool ok = i == 1 ? onlyReplaced(a, b) && b.freed > 0 :
                                i == 2 ? !a.ok && !b.ok && a.error.find(running) != std::string::npos && b.error.find(running) != std::string::npos && sameGpu && without(b.buffers, a.buffers).empty() &&
                                         without(a.buffers, b.buffers) == timed.replaced && a.pinned - b.pinned == timed.freed : a.ok && b.ok && sameGpu && a.buffers == b.buffers;
                if(!ok) d += " call "+std::to_string(i)+", "+text(p[i])+": "+std::to_string(b.held/MiB)+" and "+std::to_string(a.held/MiB)+" MiB held, "+std::to_string(b.pinned)+" and "+std::to_string(a.pinned)+" bytes pinned"+(a.error.empty() ? "" : ", "+a.error.substr(0, 120))+";";
            }
            check(d.empty(), "H8 a read left running, then a call refused while its work goes on, then others: "+(d.empty() ? std::to_string(seen[1][1].freed >> 10)+" KiB less pinned after the first two, by just what the told read freed, and as much after those that follow" : "WRONG"+d));
        }
        // (H9 one that is left running with its part's buffers, where the other stopped before it made any: what onlyItsPart allows is gone after the next
        // call. That takes a read that finds no room for a buffer before its first GPU work. A read cuts its parts to what the driver reports free,
        // so here the driver refuses the first one all the same. Of these files and amounts free some do that, of zstd too: at the others the two hold the same, or what
        // onlyReplaced allows, and the same after each later call; where it came, as much of the GPU's memory after the short read that comes last
        // but two, and the same in all after the release and the read behind it)
        {
            std::string d, at;
            int came = 0, zstdToo = 0, replaced = 0, tried = 0;
            uint64_t more = 0;
            long asked = 0;
            for(const char* name : {"lzw 72", "zstd 72", "zstd 200"}) for(const bool strict : {false, true}) for(uint64_t cap = 20; cap <= 200; cap += 12){
                std::vector<Step> p{{'r', file(name[0] == 'z' ? "zstd 40" : "lzw 40"), -1, name[0] == 'z' ? 600*MiB : 300*MiB, 0}, {'h', file(name), -1, cap*MiB, 0, strict, 2, true, 0, 0, 0, false, 1}, {'r', lzw, -1, 100*MiB, 0}, {'r', lzw, -1, 1500*MiB, 0}};
                for(const int last : {1, 0, 2}){
                    p.push_back(Step{last ? 'r' : 'f', last ? file("lzw 72") : 0, -1, 0, 0});
                    p.back().last = last;
                }
                std::vector<Seen> seen[2];
                values = strict && cap%84 == 20;   // (three amounts of each file: the values take most of the time)
                for(const bool borrows : {false, true}){
                    begin();
                    for(Step q : p){
                        if(q.last) q.cap = held() + 3*MiB;
                        seen[borrows].push_back(call(q, borrows));
                    }
                }
                tried++;
                bool itsPart = false;
                for(size_t i = 0; i < p.size(); i++){
                    const Seen &a = seen[0][i], &b = seen[1][i];
                    const bool same = a.ok == b.ok && a.held == b.held && a.tables == b.tables && a.free == b.free && a.buffers == b.buffers;
                    if(i == 1 && !same && onlyItsPart(a, b)){
                        itsPart = true;
                        zstdToo += name[0] == 'z';
                        if(!came++) at = std::string(name) + (strict ? " strict" : "") + " with " + std::to_string(cap) + " MiB free: " + std::to_string((b.held - a.held)/MiB) + " MiB more held after it, by just those buffers";
                    }
                    else if(i == 1 && !same && onlyReplaced(a, b)) replaced++;
                    else if(itsPart && !p[i].last ? !a.ok || !b.ok || b.asked > a.asked + 3 : itsPart && p[i].last == 1 ? a.held != b.held : !same || (i != 1 && !a.ok)) d += " " + std::string(name) + (strict ? " strict" : "") + " with " + std::to_string(cap) + " MiB free, call "+std::to_string(i)+", "+text(p[i])+": "+std::to_string(b.held/MiB)+" and "+std::to_string(a.held/MiB)+" MiB held, "+std::to_string(b.pinned)+" and "+std::to_string(a.pinned)+" bytes pinned, "+std::to_string(b.asked)+" and "+std::to_string(a.asked)+" questions"+(b.ok ? "" : ", "+b.error.substr(0, 120))+(a.ok ? "" : ", the other: "+a.error.substr(0, 120))+";";
                    if(itsPart && i > 1 && b.held > a.held) more = std::max(more, b.held - a.held);
                    if(itsPart && i > 1) asked = std::max(asked, b.asked - a.asked);
                }
                values = false;
            }
            check(d.empty() && came && zstdToo, "H9 a read left running with its part's buffers, where the other stopped before it made any, then others: " + std::to_string(came) + " of " + std::to_string(tried) + " so, " + std::to_string(zstdToo) + " of them zstd, " + (came ? at + ", " : std::string()) +
                  std::to_string(replaced) + " with less pinned, by what the told read freed; as much after each of the calls that follow, or, with up to " + std::to_string(more/MiB) + " MiB more after those between and up to " + std::to_string(asked) + " questions more for what is free, after the short one, and a release and another, at their end" + (d.empty() ? "" : ". WRONG" + d.substr(0, 1200)));
        }
        // (with 160 MiB and two threads: room for the start and a part beside it, but too few strips in it for two CPUs; the tiles:
        // strips that kernels have to place, from GPU buffers although the CPU decodes them. brings: the streams of the part with
        // room beside the start, of which half count, see partStreams)
        struct New { int f; uint64_t cap; int threads; double brings; };
        for(const New &q : {New{zstd, 100, 1, 33}, New{zstd, 160, 1, 142}, New{zstd, 200, 1, 189}, New{zstd, 100, 2, 33}, New{zstd, 160, 2, 142}, New{zstd, 380, 2, 400}, New{file("zstd 20"), 110, 2, 85},
                            New{file("zstd 130 (tiles)"), 160, 2, 142}}){
            const uint64_t cap = q.cap;
            const int threads = q.threads;
            if(threads > omp_get_num_procs()) continue;
            begin();
            const Seen a = call({'r', q.f, -1, cap*MiB, 1000*MiB, false, threads}, true), b = call({'r', q.f, -1, cap*MiB, 1000*MiB, false, threads}, true);
            // (what partWorth asks for; within a tenth of that either will do)
            const double asks = 2*ctcuda::partStreams[ctcuda::Zstd]*threads;
            const bool starts = std::abs(q.brings/asks - 1) < 0.1 ? a.started : q.brings > asks;
            check(a.ok && b.ok && !a.borrowed && b.borrowed == starts && a.started == starts && a.held <= (starts ? startBytes : 0)+2*MiB && b.held == a.held,
                  "H2 a new process's reads of "+files[q.f].name+" with "+std::to_string(cap)+" MiB free and "+std::to_string(threads)+(threads == 1 ? " thread: " : " threads: ")+(a.started ? "nvCOMP started, " : "nvCOMP not started, ")+
                  std::to_string(a.held/MiB)+" MiB held, then "+std::to_string(b.held/MiB)+(b.borrowed ? ", the second borrows" : ", nothing borrowed")+(a.ok && b.ok ? "" : ", WRONG "+a.error+b.error));
        }
    }
    // (first reads of a process: the pinned buffers of one that asks take the driver's first page, and with it the room it was planned
    // with. With nothing idle it must go on as the one read of a caller that does not ask, and in a block pin no less than that one,
    // which may find less room than it counted on, and go by the CPU in parts of a strip)
    if(argc < 4 && !refused) for(const char* name : {"lzw 72", "lzw 200", "zstd 40", "zstd 200", "lzw strips of 5", "lzw strips of 10", "lzw strips of 16", "lzw strips of 72", "zstd strips of 5", "zstd strips of 10", "zstd strips of 16"})
        for(const uint64_t idle : {0, 600}){
            const bool fine = argc == 3;
            const int f = file(name);
            std::string d;
            uint64_t caps = 0;
            steps = borrowed = wrong = worst = 0;
            startBytes = 0;
            tables(1024*MiB);
            for(uint64_t cap = 8*MiB; cap <= 260*MiB && d.empty(); cap += cap < 40*MiB ? (fine ? MiB/2 : MiB) : (fine ? 3*MiB : 14*MiB), caps++){
                d = differ({{'r', f, -1, cap, idle*MiB, false, 1}, {'r', f, -1, cap, idle*MiB, false, 1}}, true);
                if(!d.empty()) d = std::to_string(cap >> 10)+" KiB free: "+d;
            }
            check(d.empty() && !borrowed == !idle, std::string("H5 ")+name+", "+std::to_string(idle)+" MiB idle, "+std::to_string(caps)+" amounts of free memory: "+std::to_string(borrowed)+" reads borrowed, "+
                  (d.empty() ? "as much held and pinned as by a read that does not ask" : d));
        }
    // (each buffer is asked for with a quarter to spare, and then without: two requests)
    if(refused){
        values = true;
        uint64_t programs = 0, bad = 0;
        std::string shown;
        struct How { int from, n; };
        for(const char* name : {"lzw 72", "zstd 72", "none 40 (tiles)", "lzw strips of 16", "lzw strips of 72"}) for(const uint64_t cap : {2, 30}) for(const uint64_t idle : {0, 600})
            for(const bool grows : {false, true}) for(const How &how : {How{0, 1}, How{0, 2}, How{1, 1}, How{2, 2}, How{0, 99}, How{1, 99}}){
                const int f = file(name);
                std::vector<Step> p;
                // (a small buffer there already, which grows)
                if(grows) p.push_back({'r', file("lzw 3"), -1, 1500*MiB, 0});
                Step q{'r', f, -1, cap*MiB, idle*MiB};
                q.refuseFrom = how.from;
                q.refuse = how.n;
                p.push_back(q);
                p.push_back({'r', f, -1, cap*MiB, idle*MiB});
                startBytes = 0;
                tables(1024*MiB);
                const std::string d = differ(p, true);
                programs++;
                bad += !d.empty();
                if(!d.empty() && bad <= 12) shown += "\n       "+d;
            }
        check(!bad && borrowed > programs/20, "H7 "+std::to_string(programs)+" programs with a read whose pinned buffers are refused, the first, the second, both, all or one that grows, "+std::to_string(borrowed)+" of "+std::to_string(steps)+" reads borrowed, "+std::to_string(failed)+" without borrowing failed: "+
              (bad ? std::to_string(bad)+" with a difference"+shown : "right, and as much held and pinned as by those that do not ask"));
        for(const File &f : files) std::remove(f.path.c_str());
        check(toldShort > 0, "reads were told that they are short of memory: " + std::to_string(toldShort.load()));
        std::printf("%d checks, %d failed\n", total_, failures);
        return failures != 0;
    }
    // (CPPTIFF_GPU_KEEP_MB=128: the two pinned buffers of a read whose strips are bigger than its parts may be, by the CPU, stay for the next)
    if(std::getenv("CPPTIFF_GPU_KEEP_MB") && std::atoi(std::getenv("CPPTIFF_GPU_KEEP_MB")) == 128) for(const uint64_t idle : {0, 600}){
        const int f = file("lzw strips of 72");
        startBytes = 0;
        begin();
        const Seen a = call({'r', f, -1, 4*MiB, idle*MiB}, true), b = call({'r', f, -1, 4*MiB, idle*MiB}, true);
        check(a.ok && b.ok && a.borrowed == (idle > 0) && b.borrowed == a.borrowed && a.pinned >= 144*MiB && b.pinned == a.pinned, "H6 strips of 72 MiB, "+std::to_string(idle)+" MiB idle, CPPTIFF_GPU_KEEP_MB=128: "+
              std::to_string(a.pinned/MiB)+" MiB stay pinned, then "+std::to_string(b.pinned/MiB)+(a.borrowed ? ", borrowed" : "")+(a.ok && b.ok ? "" : ", WRONG "+a.error+b.error));
    }
    tables(0);
    steps = borrowed = wrong = worst = 0;
    aside = Aside{};
    twice = Twice{};
    const int first = argc > 3 ? std::atoi(argv[2]) : 0;
    count = argc > 3 ? std::atoi(argv[3]) : 12;
    // (every tenth program with the kernels at work and its values compared; the others for the memory alone, many times as fast)
    int bad = 0;
    std::string shown;
    for(int n = first; n < first + count; n++){
        std::mt19937 g(n), waits(n + 1000000), edge(n + 2000000);
        auto pick = [&](const uint64_t k){ return (uint64_t)(g()%k); };
        values = n%10 == 0;
        lzwAsZstd(n%3 != 0);
        startBytes = (pick(4) ? 40 : 0)*MiB;
        const bool ends = pick(2);
        // (the files of a strip a slice in the programs from 500000 on)
        const size_t kinds = n < 500000 ? plain : files.size();
        std::vector<Step> p;
        uint64_t room = (uint64_t[]){60, 150, 300, 600, 1500}[pick(5)];
        for(uint64_t i = 0, k = 4 + pick(values ? 5 : 16); i < k; i++){
            const uint64_t what = pick(40);
            Step q{what < (ends ? 3 : 1) ? 'f' : what < 7 ? 'w' : what < 9 && ends ? 'h' : 'r', (int)pick(kinds), -1, 0, 0, pick(12) == 0, pick(3) ? 2 : 1};
            if(q.kind != 'w' && !p.empty() && files[p.back().a].name[0] != 'z' && !pick(3)) while(files[q.a].name[0] != 'z') q.a = (int)pick(kinds);
            if(q.kind == 'w') q.b = (int)pick(2);
            else if(pick(6) == 0) q.b = (int)pick(kinds);
            if(pick(12) == 0) room = 40 + pick(1200);
            // (as much as the file's parts need, or a half, a quarter or an eighth, nvCOMP's start beside them or not, give or take 5 MiB)
            const uint64_t need = needs[q.a]/((uint64_t[]){1, 2, 2, 4, 8}[pick(5)])+(pick(4) ? 0 : 80*MiB)+5*MiB;
            q.cap = i == 0 && pick(3) == 0 ? 1500*MiB : pick(2) ? need-std::min(need, pick(11)*MiB) : pick(3) ? room*MiB*(30 + pick(71))/100 : pick(2) ? room*MiB : pick(60)*MiB;
            q.idle = pick(4) ? pick(700)*MiB : 0;
            q.later = waits()%2;
            // (some with next to nothing free, where a read's smallest part has room for its buffers or not)
            if(edge()%4 == 0) q.cap = edge()%17*MiB;
            p.push_back(q);
        }
        pageStep = (uint64_t[]){8, 32, 128, 1024}[edge()%4]*MiB;
        if(argc > 4) pageStep = std::strtoull(argv[4], nullptr, 10)*MiB;
        tables(pageStep);
        program = n;
        const std::string d = differ(p, false);
        bad += !d.empty();
        if(!d.empty() && bad <= 5) shown += "\n       program "+std::to_string(n)+" "+d;
    }
    work(1);
    tables(0);
    // (most programs have no such read. The share of a few programs says little)
    const bool few = (count < 100 || aside.programs*2 <= (uint64_t)count) && twice.parts <= std::max<uint64_t>(1, (uint64_t)count/200);
    check(!bad && (borrowed > steps/20 || count == 1) && few, "H3 "+std::to_string(count)+" programs from "+std::to_string(first)+", "+std::to_string(steps)+" calls, "+std::to_string(borrowed)+" borrowed: "+
          (bad ? std::to_string(bad)+" programs with a difference, "+std::to_string(wrong)+" calls worse, at most "+std::to_string(worst/MiB)+" MiB more held borrowing"+shown : "as much held after each")+
          "; "+std::to_string(count - aside.programs)+" programs with no borrowing read left running, held to no other rule; in the others "+std::to_string(aside.calls)+" calls after it ("+std::to_string(steps ? aside.calls*1000/steps : 0)+" in 1000 of all)"+(few ? "" : ", TOO MANY PROGRAMS, or too many reads left running with their part's buffers")+", "+std::to_string(aside.both)+" of them reads short in both, compared to the byte, "+std::to_string(aside.pages)+" of these with other pages of the driver's for pinned memory, by at most "+std::to_string(aside.pagesMost/MiB)+" MiB; GPU memory: "+std::to_string(aside.even)+" the same as the other to the byte, "+std::to_string(aside.calls-aside.even)+" held against a program that never borrows, at most "+std::to_string(aside.off/MiB)+
          " MiB apart; pinned memory: "+std::to_string(aside.pinnedEven)+" the same, "+std::to_string(aside.calls-aside.pinnedEven)+" held against it, at most "+std::to_string(aside.pinnedOff/MiB)+" MiB apart; "+std::to_string(aside.stays/MiB)+" and "+std::to_string(aside.pinnedStays/MiB)+" in what stays taken; "+
          std::to_string(aside.parted)+" with other memory held than the other, by at most "+std::to_string(aside.held/MiB)+" MiB, "+std::to_string(aside.pinned/MiB)+" pinned; the rule before: "+std::to_string(aside.old)+" calls set aside, "+
          std::to_string(aside.oldParted)+" called different; "+std::to_string(twice.reads)+" reads told they are short, borrowed nothing and were left running, after "+std::to_string(twice.less)+" of them less pinned memory than the other, by just what the told read freed, at most "+std::to_string(twice.most >> 10)+" KiB, and after "+std::to_string(twice.parts)+" the buffers of its part, at most "+std::to_string(twice.partMost/MiB)+" MiB, where the other stopped before it made any, with "+std::to_string(twice.after)+" calls until both held the same again, at most "+std::to_string(twice.asked)+" questions more in one"+(aside.flagged.empty() ? "" : "; called different by the rule before:"+aside.flagged)+aside.shown);
    // (each program begins with the context reset: nothing of the one before may be freed then, whose addresses may be others' by now)
    const long stray = strays();
    check(!stray, "H4 no memory freed that was not allocated, or went with a reset ("+std::to_string(stray)+")");
    for(const File &f : files) std::remove(f.path.c_str());
    std::remove((dir+"/w.tif").c_str());
    std::remove((dir+"/said.txt").c_str());
    check(toldShort > 0, "reads were told that they are short of memory: " + std::to_string(toldShort.load()));
    std::printf("%d checks, %d failed\n", total_, failures);
    return failures != 0;
}
