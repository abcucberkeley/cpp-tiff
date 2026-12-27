// What a GPU read short of GPU memory does with what is free, and when it borrows instead (ownStreams and the constants after it in
// gpu/gpucommon.h), without a GPU: tests/fakecuda.cpp stands in for the driver and tests/fakenvcomp6.cpp for nvCOMP. Nothing here says how fast
// a read is. Usage: gpuPartsTest <folder>; needs the environment that CMakeLists.txt gives its test. Every read is checked for its values
//   P1 zstd strips: two parts at a time from as much free memory on as holds two of 100 streams, else one at a time in the parts it had before
//      that was tried. Nothing refused where two go, no GPU buffer kept, as much pinned as with CPPTIFF_GPU_STRICT=1, where one part goes
//      at a time always, and no more questions for the free memory
//   P2 LZW strips in a block: parts of 64 MiB at most, and a block asked for that holds two of them; those of a call with zstd strips too are as
//      big as ever
//   P3 a read whose parts, two at a time in its own memory, would hold borrowStreams streams each borrows nothing; one with fewer asks for a block, as do all with
//      CPPTIFF_GPU_STRICT=1, which go one at a time. One with parts of a size that was set does neither. LZW never borrows, but with the hook for tests
//   P4 deflate strips: the CPUs decode them wherever they may, with one thread and with two, and nvCOMP is not started for them; the GPU does tiles, as
//      the kernels have to place them. Never two parts at a time
//   P5 a driver that gives none of the last 7.3 MiB it reports free, as much as any was found to: two parts at a time all the same, but for the
//      first 4 MiB from where the smallest two have room: there one at a time, and nothing kept. Where it keeps 0.6 MiB, two there too
//   P6 one of their GPU buffers refused, each in turn: right, one part at a time, none kept
//   P7 parts of different sizes, two at a time: no buffer refused, none kept
//   P8 no read lets go of a pinned buffer that a copy still reads
//   P9 a driver that gives much less than it reports free: one part at a time, of parts that have room, none kept
//   P10 a read that starts nvCOMP sends one part at a time, the next one two; tiles of deflate start it too
//   P12 nvCOMP that cannot start after all, found by a read's first part: its big strips then go to the CPU, whose decoded strips the pinned buffer that
//      was made for them as stored does not hold. (The stand-in's pinned memory ends at a page that nothing may touch)
//   P13 the first buffer refused, once, and once more as the read tries again: right at any amount free, and none kept by a short read
//   P11 the more memory is free, the bigger the parts, and two at a time from some amount on, with nothing in between: up to where a read has room as planned
//      and keeps its buffers, as without all this; also where that room does not hold the quarter that its buffers get with more: they are of the bytes
//      asked there. And also where the driver gives none of the last 7.3 MiB it reports free
//   P14 parts of different sizes in that range: no buffer refused or made twice, and kept
//   P15 with room for all quarters, reads that grow by 3 % each make buffers only at the first and where the quarter is used up
//   P16 a stack of 8 MiB, one part, is never short, and goes in one part, from where its buffers fit
//   P17 a stack read in one part with room, and again once the program has filled the memory: in one part from the buffers held, which stay; in more
//      parts, right, where those were given back or are too small for another stack; and one of two parts, in the smaller ones that the free memory gives. P17 to P19 for LZW in two halves too,
//      whose later reads go in the parts that the free memory gives, from the same buffers
//   P21 a stack whose one part does not fit the GPU buffers held, but its parts as cut do: those then, and nothing made, freed or asked twice
//   P18 the first read of a stack whose one part takes no more than two of its parts as cut by the free memory: in one part from where that has room, and
//      nothing refused; also where the driver gives less than it reports free, then right all the same and none kept
//   P20 (gpuPartsTest <folder> keep0, with CPPTIFF_GPU_KEEP_MB=0) a stack that the GPU buffers held take in one part, the pinned one let go by a read decoded
//      on the CPU: in one part, with no GPU buffer made and one question at most; and a batch with strips that the CPU decodes, in the parts of plenty
//   P19 two reads at once with the memory filled, the buffers of one held
//   P22 stacks of 32,768 strips cut by the free memory, whose parts with plenty of it would not do: planned once, in a first read and in the next
//   P23 a stack stored as it is: in the parts that the free memory gives, never in the bigger ones of plenty
//   PROFILE a read, one short of GPU memory and a write say nothing with CPPTIFF_GPU_PROFILE unset, empty or 0, and with 1 or on each of their lines
//   P24 a stack read with the buffers of a smaller one held: they go where there is no room beside them, with what the driver may keep, and it never goes two
//      parts at a time with more free than where it goes as planned
//   P25 a stack of which the buffers held take all but the stored bytes: buffers of the bytes asked only where the one it makes has no room for its quarter
//   P26 a stack whose one part, or two halves, the buffers held take, with a block lent: in the parts that the need told to the lender was counted for
//   P27 the first zstd read of a context: the room of nvCOMP's start counts, for one part in place of two and for the quarter: nothing refused
//   P28 no GPU buffer made any more from some request on, in MATLAB's layout, and a strip that needs a bigger one after two parts or more: those from
//      the GPU, it from pinned memory, right, and no kernel passed a decode buffer that the read does not hold. And (gpuPartsTest <folder> forms) the same change in
//      a later read in two halves, which makes no buffer: at each of its launches in turn, which finds no memory to run in
//   P30 stacks that go in one part or two uneven ones, with so much free that what their buffers leave would cut the next read: in two halves, or in more parts
//      that fill the GPU, from the first read to the last, the buffers made by the first, asked for with no more than 8 MiB above the others' (each is then made in whole pages of 2 MiB). With more free, as with
//      plenty; and so do always zstd with one thread, halves that would be too small (halfLeast in gpucommon.h), big strips and files cut by the image's rows, and a read with plenty after one in halves takes these
//   P32 (gpuPartsTest <folder> bycard, with FAKE_CC) which zstd stacks go in two halves so, by the GPU's compute capability: one on each side of every border, by the
//      limit of a part and not only their number, for three reads, the buffers made by the first; and with plenty as ever
//   P34 stacks that the free memory cuts in their first read into parts whose buffers do not hold those of plenty: of deflate and LZW never in halves but for LZW whose next reads would go so again,
//      each read in parts of an eighth of the memory that the buffers held leave, of zstd with 5 threads in halves, each read, but where they are
//      short of memory. And the deflate stack, with memory for halves, first read with the buffers of a small file held: as the free memory cuts it; the zstd one read
//      with those of one of 400 MiB held, which take its halves and the parts of plenty: in halves; and the deflate one where nvCOMP cannot size its parts of plenty, which are only looked at: no failure
//   P35 a first read of zstd with a little less free memory than its parts of plenty take: these are not planned in vain, but for the 2 MiB just below
//   P36 a file exchanged for a smaller or a larger one after out was made for it: with out's size given, an error and nothing written, alone and in a
//      batch; the size right, or not given: read
//   P37 a later read whose parts the free memory cuts, with the buffers of another file's two parts held: in the parts as cut where those take them and each fills
//      the GPU (not zstd with 5 threads), else in parts as big as each slot's buffers, more of them or fewer; a few big strips in two, zstd's in one if the buffers take it; nothing
//      made, freed or asked twice. Not where one slot holds next to nothing, nor where a pinned buffer is missing
//   P38 a later LZW read cut by the free memory, with the buffers of a big zstd stack in one slot and none for decoded strips in the other: in the parts as cut,
//      nvCOMP's temporary memory in place of those, nothing made, freed or asked twice, and the zstd stack then finds it where it was. The same with a scratch that has
//      no block, and in a call with strips stored as they are or for the CPU; not with zstd strips, nor where the second of two parts would be small. Another call, and
//      one that lets go of all buffers, while such a read is at work; and one that finds no memory for its kernels, whose second slot is set aside, or whose work does
//      not end: nothing freed in use or twice, and in the end every buffer can be let go of
//   P39 a later deflate read of strips with short last ones, with the buffers of a zstd stack's two parts held: in parts cut by the image's rows where each slot's temporary memory
//      of nvCOMP takes their strips, in place of its buffer for those, which the zstd stack then finds where it was. With a slot set aside and work that does not end too
//   P0 a batch that names files again, 8 crops of one among them: its files' own values, also of two files of one name in two folders and of one cut
//      short, which fails where a read is for the whole of it, whichever read comes first; and each file looked at once
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "oldquestion.h"
#include "gpu/gpucommon.h"
#include "parallelwritetiff.h"
#include "helperfunctions.h"
#include "tiffio.h"
typedef unsigned long long Ptr;
// The entries of ctest that the groups of checks are spread over, gpuparts_0 and on, each some minutes long, to run beside each other. A group says which it is in (mine);
// one that does not runs in every one. CMakeLists.txt says how many there are, and any other number than this fails
enum Entry { Part0, Part1, Part2, Part3, Part4, entries };
static int total_ = 0, failures = 0;
static void check(const bool ok, const std::string &what){
    total_++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    alarm(600);
}
// (the library's opens of one file, counted on their way to the C library)
static std::string counted;
static std::atomic<long> opens{0};
static int opened(const char* path, const int flags, const mode_t mode){
    static const auto next = (int(*)(const char*, int, ...))dlsym(RTLD_NEXT, "open64");
    if(!counted.empty() && counted == path) opens++;
    return next(path, flags, mode);
}
extern "C" int open(const char* path, int flags, ...){ va_list a; va_start(a, flags); const mode_t mode = flags & (O_CREAT | O_TMPFILE) ? va_arg(a, mode_t) : 0; va_end(a); return opened(path, flags, mode); }
extern "C" int open64(const char* path, int flags, ...){ va_list a; va_start(a, flags); const mode_t mode = flags & (O_CREAT | O_TMPFILE) ? va_arg(a, mode_t) : 0; va_end(a); return opened(path, flags, mode); }
static char reading[160] = "";
static void endless(int){
    const char t[] = "FAIL the check after the last line above does not end";
    if(write(1, t, sizeof t - 1) + write(1, reading, std::strlen(reading)) + write(1, "\n", 1)){}
    _exit(1);
}
int main(int argc, char** argv){
    // (gpuPartsTest <folder> fine: P11 at every step of the free memory. Else at every eighth, and at every one between two whose reads go other ways)
    const std::string dir = argc > 1 ? argv[1] : ".";
    hooks("");
    const bool fine = argc > 2 && !std::strcmp(argv[2], "fine"), keep0 = argc > 2 && !std::strcmp(argv[2], "keep0");
    // (gpuPartsTest <folder> part <k> <of how many>: the groups of one entry. Without: all)
    const int part = argc > 3 && !std::strcmp(argv[2], "part") ? std::atoi(argv[3]) : -1;
    if(argc > 2 && !std::strcmp(argv[2], "part") && (argc < 5 || std::atoi(argv[4]) != entries || part < 0 || part >= entries)){ std::printf("FAIL there are %d parts of this test\n", (int)entries); return 1; }
    const auto mine = [&](const Entry k){ return part < 0 || part == k; };
    // (a read that goes on without end fails the test: 10 minutes for each check, set anew by the one before)
    std::signal(SIGALRM, endless);
    alarm(600);
    void* lib = dlopen("libcuda.so.1", RTLD_NOW);
    auto fn = [&](const char* n){ return lib ? dlsym(lib, n) : nullptr; };
    const auto setFree = (void(*)(uint64_t))fn("fake_free"), last = (void(*)(uint64_t))fn("fake_last");
    const auto used = (uint64_t(*)())fn("fake_used"), pinnedHeld = (uint64_t(*)())fn("fake_pinnedheld");
    const auto refused = (long(*)())fn("fake_refused"), queries = (long(*)())fn("fake_queries"), allocs = (long(*)())fn("fake_allocs"), freedInUse = (long(*)())fn("fake_freedinuse");
    const auto refuse = (void(*)(long, long))fn("fake_refuse");
    const auto strays = (long(*)())fn("fake_strays");
    const auto late = (void(*)(int))fn("fake_late");
    const auto take = (int(*)(Ptr*, size_t))fn("cuMemAlloc_v2");
    const auto release = (int(*)(Ptr))fn("cuMemFree_v2");
    const auto retain = (int(*)(void**, int))fn("cuDevicePrimaryCtxRetain");
    const auto setCtx = (int(*)(void*))fn("cuCtxSetCurrent");
    if(!setFree){ std::printf("FAIL the driver found is not the stand-in, which CMakeLists.txt puts first in this test's LD_LIBRARY_PATH\n"); return 1; }
    std::string why, e;
    if(!gpuReadTiffAvailable(why)){ std::printf("FAIL the stand-in driver was not taken: %s\n", why.c_str()); return 1; }
    void* ctx = nullptr;
    retain(&ctx, 0);
    setCtx(ctx);
    // (every copy as late as a GPU's may be: a buffer filled again too soon shows. No read made again on the CPU, where wrong strips would come right)
    late(1);
    setenv("CPPTIFF_GPU_TEST_NO_CPU", "1", 1);
    const uint64_t MiB = 1 << 20, x = 1024, y = 512, ease = 6144*MiB;
    long early = 0;
    // (an output, made with plenty free)
    auto output = [&](Ptr &p, const size_t n){
        setFree(ease);
        if(take(&p, n)){ std::printf("FAIL no output\n"); std::exit(1); }
    };
    // (what f's stderr says)
    auto printed = [&](auto f){
        const std::string path = dir + "/gpuparts.txt";
        std::fflush(stderr);
        const int was = dup(2), to = open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        dup2(to, 2);
        f();
        std::fflush(stderr);
        dup2(was, 2);
        close(was);
        close(to);
        std::string text;
        if(FILE* q = std::fopen(path.c_str(), "r")){ char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, q))) text.append(b, n); std::fclose(q); }
        unlink(path.c_str());
        return text;
    };
    // (how often it says words)
    auto said = [&](const std::string &words, auto f){
        const std::string text = printed(f);
        int count = 0;
        for(size_t at = 0; (at = text.find(words, at)) != std::string::npos; at++) count++;
        return count;
    };
    // (files of 1024 x 512 slices of 16 bits in strips of so many rows, or in tiles, small once stored; or of slices that hold so many of those)
    struct Rows { std::string path; std::vector<uint16_t> v; double streams; };
    auto rowFile = [&](const std::string &name, const int codec, const uint64_t z, const uint32_t rows, const uint32_t tile = 0, const uint32_t high = 1, const bool flat = false){
        Rows f{dir + "/" + name + ".tif", std::vector<uint16_t>(x*y*z), 0};
        for(size_t i = 0; i < f.v.size(); i++) f.v[i] = flat ? (uint16_t)(i/(x*y) + i%x/64) : (uint16_t)((i/3 + i%13)*2654435761u >> (20 + (i >> 24)%3));
        TIFF* const t = TIFFOpen(f.path.c_str(), "w");
        bool ok = t != nullptr;
        const uint64_t y1 = y*high;
        std::vector<uint16_t> one(tile*tile);
        for(uint64_t s = 0; ok && s < z/high; s++){
            uint16_t* const slice = f.v.data() + s*x*y1;
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)x); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)y1); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_COMPRESSION, codec); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            if(tile){
                TIFFSetField(t, TIFFTAG_TILEWIDTH, tile); TIFFSetField(t, TIFFTAG_TILELENGTH, tile);
                for(uint32_t r = 0, n = 0; r < y1; r += tile) for(uint32_t q = 0; q < x; q += tile, n++){
                    for(uint32_t j = 0; j < tile; j++) std::memcpy(&one[j*tile], slice + (r + j)*x + q, tile*2);
                    ok = TIFFWriteEncodedTile(t, n, one.data(), (tmsize_t)one.size()*2) >= 0 && ok;
                }
            }
            else{
                TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, rows);
                for(uint32_t r = 0; r*rows < y1; r++) ok = TIFFWriteEncodedStrip(t, r, slice + r*rows*x, (tmsize_t)(std::min<uint64_t>(rows, y1 - r*rows)*x*2)) >= 0 && ok;
            }
            ok = TIFFWriteDirectory(t) && ok;
        }
        if(t) TIFFClose(t);
        if(!ok){ std::printf("FAIL no file\n"); std::exit(1); }
        // (as the library counts them: strips, or 128 KiB of zstd where strips are bigger)
        f.streams = (double)std::max<uint64_t>(tile ? z*x*y/tile/tile : z*(y/rows), codec == COMPRESSION_ZSTD ? f.v.size()*2 >> 17 : 0);
        return f;
    };
    // (what a read did. two, one: parts at a time; cpu: the CPU decoded all; kept: GPU memory more after it than before)
    struct Went { bool ok = false, two = false, one = false, cpu = false, exact = false; int parts = 0, plans = 0; long refused = 0, asked = 0, made = 0; uint64_t pinned = 0, kept = 0, held = 0, limit = 0; };
    std::string wrong;
    const auto work = (void(*)(int))fn("fake_work");
    // (values: whether they are looked at; besides: what is free beside the whole MiB)
    bool values = true;
    uint64_t besides = 0;
    // (how many buffers are refused from the one said on)
    long refusals = 1;
    auto once = [&](const std::vector<const Rows*> &files, const Ptr out, const uint64_t mb, const int threads, GpuTiffScratch* s = nullptr, const bool strict = false, const long refusedAt = -1, const bool next = false){
        Went w;
        // (next: one more, with what the last one left)
        if(!next){
            setFree(ease);
            gpuReleaseTiffBuffers();
        }
        const uint64_t before = used();
        std::vector<GpuTiffRead> reads;
        uint64_t at = 0;
        for(const Rows* f : files){ reads.push_back(GpuTiffRead{f->path, {}, (void*)(uintptr_t)(out + at)}); at += f->v.size()*2; }
        if(values) std::memset((void*)out, 1, at);
        if(!next) setFree(mb*MiB + besides);
        refused(); queries(); allocs();
        if(refusedAt >= 0) refuse(refusedAt, refusals);
        setenv("CPPTIFF_GPU_STRICT", strict ? "1" : "0", 1);
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        e.clear();
        // (a minute for a read, which takes less than a second)
        std::snprintf(reading, sizeof reading, ": a read of %llu MiB with %llu MiB free", (unsigned long long)(at >> 20), (unsigned long long)mb);
        alarm(60);
        const std::string text = printed([&]{ w.ok = askedRead(reads, false, nullptr, threads, e, s) == 0; });
        alarm(600);
        reading[0] = 0;
        unsetenv("CPPTIFF_GPU_PROFILE");
        setenv("CPPTIFF_GPU_STRICT", "0", 1);
        refuse(0, 0);
        w.refused = refused(); w.asked = queries(); w.pinned = pinnedHeld(); w.kept = used() - std::min(used(), before); w.held = used(); w.made = allocs();
        at = 0;
        if(w.ok && values) for(const Rows* f : files){ w.ok = w.ok && !std::memcmp((void*)(out + at), f->v.data(), f->v.size()*2); at += f->v.size()*2; }
        const size_t in = text.find(" reads in ");
        w.parts = in == std::string::npos ? 0 : std::atoi(text.c_str() + in + 10);
        const size_t by = text.find(" parts planned ");
        w.plans = by == std::string::npos ? 0 : std::atoi(text.c_str() + by + 15);
        const size_t most = text.find("parts of at most ");
        w.limit = most == std::string::npos ? 0 : std::strtoull(text.c_str() + most + 17, nullptr, 10);
        w.two = text.find("two parts at a time") != std::string::npos;
        w.one = text.find("one part at a time") != std::string::npos;
        w.exact = text.find("buffers of the bytes asked") != std::string::npos;
        w.cpu = text.find("strips decoded on the host and placed") != std::string::npos;
        if(!w.ok && !(s && s->isShort)) wrong += " WRONG with " + std::to_string(mb) + " MiB free: " + e.substr(0, 160);
        return w;
    };
    // (f's reads without the work of their strips, which takes the stand-in most of the time: for what they ask, make and keep. No values then)
    auto memoryOnly = [&](auto f){
        work(0);
        values = false;
        const Went w = f();
        work(1);
        values = true;
        return w;
    };
    auto how = [&](const Went &w){ return std::to_string(w.parts) + (w.two ? " by two" : w.one ? " by one" : w.cpu ? " by the CPU" : w.exact ? " exact" : ""); };
    auto shown = [&](const std::string &what, const std::string &seen, const bool ok){ check(ok && wrong.empty(), what + ":" + seen + (wrong.empty() ? "" : ". WRONG" + wrong)); wrong.clear(); };
    if(argc > 2 && !std::strcmp(argv[2], "forms")){
        Ptr out = 0;
        std::string seen;
        // (P28 in halves, in MATLAB's layout: a later read, which makes no buffer, whose n-th launch finds no memory for the kernels. It gives its buffers
        // back and gets no other, so that the parts from there on come from pinned memory.)
        const auto noLaunch = (void(*)(long))fn("fake_nolaunch");
        struct Form { const char* name; int codec, threads; uint64_t z; };
        for(const Form &q : {Form{"deflate, 140 MiB, in halves", COMPRESSION_ADOBE_DEFLATE, 1, 140}, Form{"LZW, 140 MiB, in halves", COMPRESSION_LZW, 1, 140},
                             Form{"zstd, 160 MiB, 5 threads, in halves", COMPRESSION_ZSTD, 5, 160}}){
            if(q.threads > 1) hooks("halfcpus:5");
            const Rows many = rowFile("gpupartsform", q.codec, q.z, 32);
            const size_t bytes = many.v.size()*2;
            std::vector<uint16_t> want(many.v.size());
            for(uint64_t i = 0; i < want.size(); i++) want[i/(x*y)*x*y + i%(x*y)/x + i%x*y] = many.v[i];
            output(out, bytes);
            const uint64_t mb = 8*q.z;
            seen.clear();
            int after[2] = {0, 0};
            long gone = 0;
            for(int n = 0; n < 40; n++){
                // (the first read, and a later one as it goes with nothing in its way)
                memoryOnly([&]{ return once({&many}, out, mb, q.threads); });
                const Went plain = memoryOnly([&]{ return once({&many}, out, mb, q.threads, nullptr, false, -1, true); });
                if(plain.parts != 2 || plain.made || plain.limit < (q.z/2 - 1)*MiB || plain.limit > (q.z/2 + 1)*MiB) wrong += " not in halves: " + how(plain) + "/" + std::to_string(plain.limit/MiB) + ";";
                std::memset((void*)out, 1, bytes);
                strays();
                refuse(0, 1 << 30);
                noLaunch(n);
                e.clear();
                bool ok = false;
                setenv("CPPTIFF_GPU_PROFILE", "1", 1);
                const std::string text = printed([&]{ ok = askedRead({GpuTiffRead{many.path, {}, (void*)(uintptr_t)out}}, true, nullptr, q.threads, e) == 0; });
                unsetenv("CPPTIFF_GPU_PROFILE");
                refuse(0, 0);
                noLaunch(-1);
                const long lost = strays();
                const size_t in = text.find(" reads in "), by = text.find("placed from pinned memory, no GPU buffers (");
                const int parts = in == std::string::npos ? 0 : std::atoi(text.c_str() + in + 10), pinnedOnes = by == std::string::npos ? 0 : std::atoi(text.c_str() + by + 43);
                const std::string at = " launch " + std::to_string(n) + " refused: ";
                if(!ok) wrong += at + e.substr(0, 160) + ";";
                else if(std::memcmp((void*)out, want.data(), bytes)) wrong += at + "other values;";
                if(lost) wrong += at + std::to_string(lost) + " decode buffers passed that the read does not hold;";
                gone += lost;
                seen += " " + std::to_string(parts) + (pinnedOnes ? "/" + std::to_string(pinnedOnes) : "");
                // (more launches than the read makes: done)
                if(!pinnedOnes) break;
                if(parts - pinnedOnes < 2) after[parts - pinnedOnes]++;
            }
            hooks("");
            // (the change before each of the parts)
            const bool all = after[0] && after[1];
            shown(std::string("P28 ") + q.name + ", a launch that finds no memory, and no buffer after it: parts, and those of them from pinned memory", seen + "; changed before any part " + std::to_string(after[0]) + " times, after one " + std::to_string(after[1]) +
                  ", " + std::to_string(gone) + " decode buffers passed that the read does not hold", all);
            release(out);
            unlink(many.path.c_str());
        }
        std::printf("%d of %d GPU parts checks passed\n", total_ - failures, total_);
        return failures ? 1 : 0;
    }
    if(argc > 2 && !std::strcmp(argv[2], "bycard")){
        // (P32. The stand-in says FAKE_CC as its compute capability. No values, which do not depend on it, but in one read)
        const int cc = std::atoi(std::getenv("FAKE_CC") ? std::getenv("FAKE_CC") : "80");
        const bool newer = cc == 70 || cc == 89, ten = cc == 100;
        // (free: MiB free for each MiB of the stack. 7: so few that the parts as cut fill the GPU, four or more, and fit the buffers of halves)
        struct Stack { uint64_t z; int threads; bool halves; uint64_t free = 8; };
        const std::vector<Stack> stacks = newer ? std::vector<Stack>{{120, 5, false}, {144, 4, false}, {144, 5, true}}
                                        : ten ? std::vector<Stack>{{160, 5, false}, {264, 5, false}, {272, 4, false}, {272, 5, true}, {320, 5, false}}
                                              : std::vector<Stack>{{144, 5, false}, {160, 4, false}, {160, 5, true}, {288, 5, true, 7}, {320, 5, false}};
        setenv("CPPTIFF_GPU_TEST_FAIL", "halfcpus:5", 1);   // (a machine with fewer CPUs too)
        Rows many;
        for(size_t i = 0; i < stacks.size(); i++){
            const Stack &q = stacks[i];
            if(!i || q.z != stacks[i - 1].z) many = rowFile("gpupartscard", COMPRESSION_ZSTD, q.z, 32, 0, 1, true);
            Ptr out = 0;
            output(out, q.z*MiB);
            // (the limit of halves: half of the decoded bytes, with 64 bytes for each strip, a strip, and 64 bytes. Parts as the free memory cuts them can be as big but for a few strips)
            const uint64_t evenly = (q.z*MiB + 64*q.z*16 + 1)/2 + 65536 + 64;
            const Went plenty = memoryOnly([&]{ return once({&many}, out, 25*q.z, q.threads); });
            bool right = plenty.parts == (q.z < 256 ? 1 : 2) && plenty.limit != evenly;
            std::string seen = " " + how(plenty) + " with plenty, then";
            uint64_t held = 0;
            for(int k = 1; k <= 3; k++){
                const auto one = [&]{ return once({&many}, out, q.z*q.free, q.threads, nullptr, false, -1, k > 1); };
                const Went w = k == 2 && q.halves && cc == 80 ? one() : memoryOnly(one);
                if(k == 1) held = w.held;
                right = right && w.ok && !w.one && !w.two && (w.limit == evenly) == q.halves && (k > 1 || w.kept <= plenty.kept + 8*MiB);
                if(q.halves) right = right && w.parts == 2 && (k == 1 || (!w.made && w.asked <= 1 && w.held == held));
                else right = right && (k > 1 || w.parts == plenty.parts);
                seen += " " + how(w) + "/" + std::to_string(w.limit/MiB) + (k > 1 && w.made ? "+" + std::to_string(w.made) : "");
            }
            shown("P32 zstd, compute capability " + std::to_string(cc) + ", " + std::to_string(q.z) + " MiB, " + std::to_string(q.threads) + " threads, " + std::to_string(q.z*q.free) + " MiB free, three reads, parts/the most MiB of one (+ buffers made)", seen, right);
            release(out);
        }
        unlink(many.path.c_str());
        std::printf("%d of %d GPU parts checks passed\n", total_ - failures, total_);
        return failures ? 1 : 0;
    }
    if(keep0){
        // (a stack that packs well leaves a big GPU buffer for what is decoded. A read that the CPU decodes makes the one for what is stored bigger, and
        // the pinned one, which it lets go as it ends. Both GPU buffers then hold a third stack in one part, for which only the pinned one is missing)
        const Rows flat = rowFile("gpupartspin3", COMPRESSION_LZW, 160, 64, 0, 1, true), f = rowFile("gpupartspin", COMPRESSION_LZW, 72, 64), few = rowFile("gpupartspin2", COMPRESSION_PACKBITS, 60, 64);
        Ptr out = 0;
        output(out, 160*MiB);
        const Went first = once({&flat}, out, 6000, 1);
        setFree(140*MiB);
        const Went small = once({&few}, out, 140, 1, nullptr, false, -1, true);
        setFree(40*MiB);
        const Went w = once({&f}, out, 40, 1, nullptr, false, -1, true);
        shown("P20 LZW, 72 MiB, with 40 MiB free and GPU buffers held that take it in one part, but no pinned one", " " + how(first) + ", " + how(small) + ", " + std::to_string(small.pinned >> 10) + " KiB pinned, " + std::to_string(small.held >> 20) + " MiB held, then " + how(w) + ", " + std::to_string(w.made) + " buffers made, " + std::to_string(w.asked) + " questions, " + std::to_string(w.pinned >> 10) + " KiB pinned, " + std::to_string(w.held >> 20) + " MiB held",
              first.parts == 1 && small.pinned < MiB && how(w) == "1" && !w.made && w.asked <= 1);
        release(out);
        unlink(f.path.c_str());
        unlink(few.path.c_str());
        unlink(flat.path.c_str());
        // (with strips that the CPU decodes beside them no part stages more than 64 MiB: the GPU buffers held take each part of plenty, and less than all the
        // LZW strips decode to)
        const Rows lzw = rowFile("gpupartspin4", COMPRESSION_LZW, 120, 64, 0, 1, true), pack = rowFile("gpupartspin5", COMPRESSION_PACKBITS, 70, 64);
        output(out, 310*MiB);
        // (1,060 MiB free: enough for the parts of plenty, and what is left after the read for smaller ones alone, by which the next read plans)
        const Went big = once({&lzw, &pack, &lzw}, out, 1060, 1);
        setFree(40*MiB);
        const Went again = once({&lzw, &pack, &lzw}, out, 40, 1, nullptr, false, -1, true);
        shown("P20 LZW, PackBits and LZW, 310 MiB, with room and with 40 MiB free and the GPU buffers held", " " + how(big) + ", " + std::to_string(big.kept >> 20) + " MiB kept, then " + how(again) + ", " + std::to_string(again.made) + " buffers made",
              how(big) == "2" && how(again) == "2" && !again.made);
        release(out);
        unlink(lzw.path.c_str());
        unlink(pack.path.c_str());
        // (P37's first case, but that a read let the first slot's pinned buffer go: in the one part of plenty, not in three. All of them pack well: see above)
        const Rows shape = rowFile("gpupartspin6", COMPRESSION_LZW, 280, 64, 0, 1, true), many = rowFile("gpupartspin7", COMPRESSION_LZW, 128, 64, 0, 1, true), little = rowFile("gpupartspin8", COMPRESSION_PACKBITS, 60, 64);
        output(out, 280*MiB);
        setenv("CPPTIFF_GPU_PART_MAX_MB", "201", 1);
        const Went two = memoryOnly([&]{ return once({&shape}, out, 6000, 1); });
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        setFree(140*MiB);
        const Went gone = once({&little}, out, 140, 1, nullptr, false, -1, true);
        setFree(40*MiB);
        const Went one = once({&many}, out, 40, 1, nullptr, false, -1, true);
        shown("P37 LZW, 128 MiB, with the GPU buffers of two parts of 200 and 80 MiB held, but not the first pinned one, and 40 MiB free", " " + how(two) + ", " + how(gone) + ", " + std::to_string(gone.pinned >> 10) + " KiB pinned, then " + how(one) + ", " +
              std::to_string(one.made) + " buffers made", two.parts == 2 && gone.pinned < two.pinned && how(one) == "1" && !one.made);
        release(out);
        for(const Rows* q : {&shape, &many, &little}) unlink(q->path.c_str());
        std::printf("%d of %d GPU parts checks passed\n", total_ - failures, total_);
        return failures ? 1 : 0;
    }
    // (a file whose first strips take little of the pinned buffer and whose later ones as much as they decode to: the parts, two at a time in what
    // is free, have different sizes, the first of each slot not the biggest of any buffer)
    if(mine(Part4)) for(const char* codec : {"zstd", "lzw"}){
        const uint64_t z = 256;
        std::vector<uint16_t> v(x*y*z);
        uint32_t noise = 1;
        for(size_t i = 0; i < v.size(); i++){
            noise ^= noise << 13; noise ^= noise >> 17; noise ^= noise << 5;
            const size_t s = i/(x*y);
            v[i] = (uint16_t)(s < z/3 ? s + i%x/64 : s < 2*z/3 ? (noise & 15) + s : noise);
        }
        const std::string path = dir + "/gpupartsgrow.tif";
        if(writeTiffParallelHelper(path.c_str(), v.data(), 16, "w", x, y, z, 0, false, codec, 1, 0, 1)){ std::printf("FAIL no file\n"); return 1; }
        Ptr out = 0;
        output(out, v.size()*2);
        auto once = [&]{
            std::memset((void*)out, 1, v.size()*2);
            e.clear();
            return askedRead({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, false, nullptr, 1, e) == 0 && !std::memcmp((void*)out, v.data(), v.size()*2);
        };
        setFree(ease);
        once();
        std::string wrong, seen;
        for(const uint64_t mb : {240, 200, 160, 120, 90, 60, 40, 24}){
            setFree(ease);
            gpuReleaseTiffBuffers();
            const uint64_t before = used();
            setFree(mb*MiB);
            refused();
            bool ok = false;
            setenv("CPPTIFF_GPU_PROFILE", "1", 1);
            const int two = said("two parts at a time", [&]{ ok = once(); });
            unsetenv("CPPTIFF_GPU_PROFILE");
            const long no = refused();
            if(!ok) wrong += " with " + std::to_string(mb) + " MiB free: " + e.substr(0, 120);
            if(two && no) wrong += " " + std::to_string(no) + " refused with " + std::to_string(mb) + " MiB free";
            if(used() > before) wrong += " " + std::to_string((used() - before) >> 10) + " KiB kept with " + std::to_string(mb) + " MiB free";
            seen += (seen.empty() ? "" : ", ") + std::to_string(mb) + (two ? " MiB: two" : " MiB: one");
        }
        check(wrong.empty() && seen.find("two") != std::string::npos, std::string("P7 ") + codec + ", later parts bigger than the first, at a time with so much free: " + seen + (wrong.empty() ? "" : ". WRONG" + wrong));
        release(out);
        unlink(path.c_str());
    }
    // (every buffer refused from the n-th request on, in MATLAB's layout: a stack in parts of 16 MiB, then an image that is one strip of 32 MiB, which no
    // buffer made for those holds and which cannot be cut. Where the stack's first parts had their buffers, they come from the GPU, and that strip from
    // pinned memory)
    if(mine(Part2)) for(const bool z : {true, false}){
        const uint32_t high = 32;
        const Rows small = rowFile("gpupartsone", z ? COMPRESSION_ZSTD : COMPRESSION_LZW, 40, 64), tall = rowFile("gpupartsone2", z ? COMPRESSION_ZSTD : COMPRESSION_LZW, high, (uint32_t)y*high, 0, high);
        const size_t bytes = (small.v.size() + tall.v.size())*2;
        // (both in MATLAB's layout, one behind the other)
        std::vector<uint16_t> want;
        for(const Rows* f : {&small, &tall}){
            const uint64_t y1 = f == &tall ? y*high : y, at = want.size();
            want.resize(at + f->v.size());
            for(uint64_t i = 0; i < f->v.size(); i++) want[at + i/(x*y1)*x*y1 + i%(x*y1)/x + i%x*y1] = f->v[i];
        }
        Ptr out = 0;
        output(out, bytes);
        std::string seen;
        int midway = 0;
        long gone = 0;
        setenv("CPPTIFF_GPU_PART_MAX_MB", "16", 1);
        for(int n = 0; n < 16; n++){
            setFree(ease);
            gpuReleaseTiffBuffers();
            std::memset((void*)out, 1, bytes);
            strays();
            refuse(n, 1 << 30);
            e.clear();
            bool ok = false;
            setenv("CPPTIFF_GPU_PROFILE", "1", 1);
            const std::string text = printed([&]{ ok = askedRead({GpuTiffRead{small.path, {}, (void*)(uintptr_t)out}, GpuTiffRead{tall.path, {}, (void*)(uintptr_t)(out + small.v.size()*2)}}, true, nullptr, 1, e) == 0; });
            unsetenv("CPPTIFF_GPU_PROFILE");
            refuse(0, 0);
            const long lost = strays();
            const size_t in = text.find(" reads in "), by = text.find("placed from pinned memory, no GPU buffers (");
            const int parts = in == std::string::npos ? 0 : std::atoi(text.c_str() + in + 10), pinnedOnes = by == std::string::npos ? 0 : std::atoi(text.c_str() + by + 43);
            const std::string at = " refused from request " + std::to_string(n) + " on: ";
            if(!ok) wrong += at + e.substr(0, 160) + ";";
            else if(std::memcmp((void*)out, want.data(), bytes)) wrong += at + "other values;";
            if(lost) wrong += at + std::to_string(lost) + " decode buffers passed that the read does not hold;";
            gone += lost;
            midway += pinnedOnes && parts - pinnedOnes >= 2;
            seen += " " + std::to_string(parts) + (pinnedOnes ? "/" + std::to_string(pinnedOnes) : "");
        }
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        shown(std::string("P28 ") + (z ? "zstd" : "LZW") + ", MATLAB's layout, no buffer from a request on: parts, and those of them from pinned memory", seen + "; " + std::to_string(midway) + " reads changed after two parts or more, " + std::to_string(gone) + " decode buffers passed that the read does not hold", midway > 0);
        release(out);
        unlink(small.path.c_str());
        unlink(tall.path.c_str());
    }
    if(mine(Part4)){
        const Rows zstd = rowFile("gpupartsz", COMPRESSION_ZSTD, 160, 64), lzw = rowFile("gpupartsl", COMPRESSION_LZW, 200, 128), little = rowFile("gpupartss", COMPRESSION_LZW, 96, 16), many = rowFile("gpupartsm", COMPRESSION_ZSTD, 96, 16);
        Ptr out = 0, block = 0;
        output(out, 400*MiB);
        output(block, 1500*MiB);
        std::string seen;
        once({&zstd}, out, 6000, 1);
        int fewest = 0, twos = 0, ones = 0;
        for(const uint64_t mb : {90, 105, 120, 135, 150, 165, 180, 195, 210, 240, 300, 450}){
            const Went w = once({&zstd}, out, mb, 1), s = once({&zstd}, out, mb, 1, nullptr, true);
            const std::string at = " " + std::to_string(mb) + " MiB free";
            if(w.two && !twos++) fewest = w.parts;
            ones += w.one;
            if(!w.two && (twos || !w.one || w.parts != s.parts)) wrong += at + ": " + how(w) + ", strict " + how(s) + ";";
            if(w.two && w.refused) wrong += at + ": " + std::to_string(w.refused) + " refused;";
            if(s.two || w.kept || w.pinned != s.pinned || w.asked > s.asked)
                wrong += at + ": " + std::to_string(w.kept >> 10) + " KiB kept, " + std::to_string(w.pinned >> 10) + " KiB pinned, strict " + std::to_string(s.pinned >> 10) + ", " + std::to_string(w.asked) + " questions, strict " + std::to_string(s.asked) + ";";
            seen += at + " " + how(w) + (w.parts == s.parts ? "" : " (strict " + how(s) + ")") + ",";
        }
        // (12.8 parts of 100 streams)
        shown("P1 zstd, a thread, 1280 streams, parts with", seen, twos && ones && fewest >= 9 && fewest <= 14);
        seen.clear();
        // (LZW as zstd, but for the last cases of P3, where it borrows nothing: its parts in a block that a caller hands over must be right all the same)
        auto lzwAsZstd = [&](const bool on){ hooks(on ? "lzwborrows:0" : ""); };
        lzwAsZstd(true);
        once({&lzw}, out, 6000, 2);
        uint64_t needs[2] = {0, 0};
        for(const bool mixed : {false, true}){
            const std::vector<const Rows*> files = mixed ? std::vector<const Rows*>{&lzw, &zstd} : std::vector<const Rows*>{&lzw};
            GpuTiffScratch asks, fills;
            asks.askShort = true;
            once(files, out, 100, 2, &asks);
            needs[mixed] = asks.needed;
            fills.base = (void*)(uintptr_t)block;
            fills.bytes = std::min<uint64_t>(asks.needed, 1500*MiB);
            fills.nothingCached = fills.fillBlock = true;
            const Went w = once(files, out, 100, 2, &fills);
            if(!asks.isShort || (mixed ? w.parts > 4 : w.parts != 4) || fills.used < fills.bytes/10*9 || fills.needed != asks.needed) wrong += std::string(mixed ? " with zstd" : "") + " in a block;";
            seen += std::string(mixed ? ", with 160 of zstd " : " in a block ") + std::to_string(w.parts) + " parts, " + std::to_string(fills.used >> 20) + " of " + std::to_string(asks.needed >> 20) + " MiB used";
        }
        shown("P2 LZW, 200 MiB", seen, needs[0] && needs[0] < 340*MiB);
        // (streams: of one of two parts of its own, half of what the read says of its parts where one goes at a time. A third off either way, as the last
        // part is smaller and the parts are cut a little below what fits. The read with most memory has room as planned)
        // (borrows: 1 always, 0 never, -1 where the parts hold too few)
        struct Case { const char* what; const Rows &f; int threads; std::vector<uint64_t> mbs; int borrows; };
        for(const Case &c : {Case{"zstd, strips of 32 KiB, a thread", many, 1, {50, 60, 70, 80, 90, 100, 110, 120, 140, 170, 200, 250, 300}, -1}, Case{"zstd, strips of 128 KiB, a thread", zstd, 1, {100, 200, 400, 700, 900}, -1},
                             Case{"zstd, strips of 128 KiB, 2 threads", zstd, 2, {250, 400, 700, 900}, -1}, Case{"LZW as zstd, strips of 32 KiB", little, 2, {20, 25, 30, 35, 40, 45, 50, 60, 70, 100}, -1}, Case{"LZW as zstd, strips of 256 KiB", lzw, 2, {60, 90, 120}, 1},
                             Case{"LZW, strips of 32 KiB", little, 2, {20, 25, 30, 35, 40, 45, 50, 60, 70, 100}, 0}, Case{"LZW, strips of 256 KiB", lzw, 2, {60, 90, 120}, 0}}){
            seen.clear();
            lzwAsZstd(c.borrows);
            int told = 0, not_ = 0;
            for(const uint64_t mb : c.mbs){
                GpuTiffScratch asks;
                asks.askShort = true;
                once({&c.f}, out, mb, c.threads, &asks);
                const Went w = once({&c.f}, out, mb, c.threads);
                const double streams = c.f.streams/w.parts*(w.one ? 0.5 : 1);
                (asks.isShort ? told : not_)++;
                if((c.borrows && (asks.isShort ? streams > ctcuda::borrowStreams[ctcuda::Zstd]*4/3 : streams < ctcuda::borrowStreams[ctcuda::Zstd]*0.65)) || (c.borrows > 0 && !asks.isShort) || (!c.borrows && asks.isShort) || (asks.isShort ? !w.two && !w.one : w.cpu)) wrong += " with " + std::to_string(mb) + " MiB free;";
                seen += " " + std::to_string(mb) + " MiB free " + std::to_string((int)streams) + " streams, " + (asks.isShort ? "a block" : "none") + ",";
            }
            shown(std::string("P3 ") + c.what, seen, (told || !c.borrows) && (c.borrows > 0 || not_));
        }
        lzwAsZstd(false);
        seen.clear();
        {
            GpuTiffScratch asks, set;
            asks.askShort = set.askShort = true;
            // (with as much free as lets one without it borrow nothing, above)
            once({&many}, out, 200, 1, &asks, true);
            const Went w = once({&many}, out, 200, 1, nullptr, true);
            if(!asks.isShort || !w.one) wrong += " strict;";
            // (no read whose parts have a size that was set is told that it is short, or sends two smaller ones)
            setenv("CPPTIFF_GPU_PART_MAX_MB", "150", 1);
            const Went z = once({&zstd}, out, 700, 1, &set), l = once({&lzw}, out, 250, 2, &set);
            unsetenv("CPPTIFF_GPU_PART_MAX_MB");
            if(set.isShort || z.two || l.two) wrong += " parts of 150 MiB;";
            seen = std::string(" CPPTIFF_GPU_STRICT=1, strips of 32 KiB, 200 MiB free ") + (asks.isShort ? "a block, " : "none, ") + how(w) + ", CPPTIFF_GPU_PART_MAX_MB=150, 700 MiB free " + (set.isShort ? "a block, " : "none, ") + how(z) + ", LZW " + how(l);
        }
        shown("P3 zstd", seen, true);
        release(block);
        // (amounts that no size was chosen for)
        seen.clear();
        // (the values are not looked at here)
        int two = 0, fell = 0;
        work(0);
        values = false;
        for(const bool z : {false, true}){
            const Rows* const f = z ? &zstd : &little;
            const int threads = z ? 1 : 2;
            uint64_t from = 0;
            for(uint64_t mb = z ? 200 : 24; mb < (z ? 420u : 150u); mb += z ? 5 : 1){
                const std::string with = " with " + std::to_string(mb) + " MiB free;";
                const Went w = once({f}, out, mb, threads);
                last(7500*1024);
                const Went none = once({f}, out, mb, threads);
                last(0);
                if(w.two && !from) from = mb;
                two += w.two;
                if(!w.two || none.two) continue;
                fell++;
                last(600*1024);
                const Went most = once({f}, out, mb, threads);
                last(0);
                if(mb >= from + 4 || !none.one || none.kept) wrong += std::string(z ? " zstd " : " LZW ") + how(w) + ", then " + how(none) + ", " + std::to_string(none.refused) + " refused, " + std::to_string(none.kept >> 10) + " KiB kept," + with;
                if(!most.two || most.refused || most.kept) wrong += std::string(z ? " zstd " : " LZW ") + how(most) + " and " + std::to_string(most.refused) + " refused where 0.6 MiB are kept back," + with;
            }
        }
        work(1);
        values = true;
        shown("P5 the last 7.3 MiB reported free given to none: two parts at a time with " + std::to_string(two) + " amounts free,", " one at a time for it with " + std::to_string(fell), two > 150 && fell >= 3);
        // (whatever is asked for: the read comes down to parts that have room)
        seen.clear();
        for(const bool z : {false, true}){
            const uint64_t mb = z ? 300 : 90, none = z ? 180 : 50;
            last(none*MiB);
            const Went w = once({z ? &zstd : &little}, out, mb, z ? 1 : 2), s = once({z ? &zstd : &little}, out, mb, z ? 1 : 2, nullptr, true);
            last(0);
            seen += " " + std::to_string(none) + " of " + std::to_string(mb) + " MiB: " + how(w) + ", " + std::to_string(w.refused) + " refused (strict " + how(s) + ", " + std::to_string(s.refused) + "),";
            if(!w.refused || w.refused > s.refused + 1 || !w.one || w.two || w.kept) wrong += " " + std::to_string(w.refused) + " refused, " + std::to_string(w.kept >> 10) + " KiB kept with " + std::to_string(mb) + " MiB free;";
        }
        shown("P9 two parts at a time planned, much of the free memory given to none, parts then", seen, true);
        for(const bool z : {false, true}){
            const Rows &f = z ? zstd : little;
            int came = 0, all = 0;
            std::string kept;
            for(int first = 0; first < 10; first++){
                const Went w = once({&f}, out, z ? 300 : 90, z ? 1 : 2, nullptr, false, first);
                came += w.two;
                all += w.refused > 0;
                if(w.refused && !w.one) wrong += " buffer " + std::to_string(first) + ": " + how(w) + ";";
                if(w.kept) wrong += " buffer " + std::to_string(first) + ": " + std::to_string(w.kept >> 10) + " KiB kept;";
            }
            shown(std::string("P6 ") + (z ? "zstd" : "LZW") + ", two parts at a time, one buffer refused, each in turn", " " + std::to_string(all) + " refused, two parts at a time all the same in " + std::to_string(came), all >= 4 && all < 10 && came == 10 - all);
        }
        for(const Rows* f : {&lzw, &little, &many}) unlink(f->path.c_str());
        const Rows deflate = rowFile("gpupartsd", COMPRESSION_ADOBE_DEFLATE, 64, 16), tiles = rowFile("gpupartst", COMPRESSION_ADOBE_DEFLATE, 64, 0, 128);
        // (in a context where nvCOMP has not started, whose start takes 40 MiB: a short read that the CPUs decode leaves it so, and takes no more than the
        // page of the library's smallest buffers)
        const char* const nv = std::getenv("CPPTIFF_NVCOMP_LIBRARY");
        void* const nvcomp = nv ? dlopen(nv, RTLD_NOW) : nullptr;
        const auto starts = nvcomp ? (void(*)(size_t))dlsym(nvcomp, "fake_start") : nullptr;
        const auto decoded = nvcomp ? (long(*)())dlsym(nvcomp, "fake_decodes") : nullptr;
        const auto reset = (void(*)())fn("fake_reset");
        if(!starts || !decoded){ std::printf("FAIL no stand-in for nvCOMP\n"); return 1; }
        early += freedInUse();
        reset();
        starts(40*MiB);
        output(out, 400*MiB);
        seen.clear();
        for(const bool started : {false, true}){
            if(started) once({&deflate}, out, 6000, 2);
            for(const uint64_t mb : {120, 60}) for(const int threads : {2, 1}) for(const Rows* f : {&deflate, &tiles}){
                if(!started && f == &tiles) continue;
                decoded();
                const Went w = once({f}, out, mb, threads);
                const bool cpu = f == &deflate, by = decoded() > 0;
                const std::string at = std::string(f == &tiles ? " tiles, " : " ") + (started ? "" : "nvCOMP not started, ") + std::to_string(threads) + (threads > 1 ? " threads, " : " thread, ") + std::to_string(mb) + " MiB free ";
                if(w.cpu != cpu || by == cpu || w.two || w.one == cpu || w.kept > (started ? 0 : 2*MiB)) wrong += at + (by ? "nvCOMP, " : "") + std::to_string(w.kept >> 10) + " KiB kept;";
                seen += at + how(w) + ",";
            }
        }
        shown("P4 deflate, parts with", seen, true);
        // (nor does a read that starts nvCOMP send two parts at a time: the next one does)
        early += freedInUse();
        reset();
        output(out, 400*MiB);
        decoded();
        const Went first = once({&zstd}, out, 220, 1);
        const bool by = decoded() > 0;
        const Went then = once({&zstd}, out, 220, 1);
        // (nor do two CPUs decode tiles of deflate in place of it, which they do for strips)
        early += freedInUse();
        reset();
        output(out, 400*MiB);
        decoded();
        const Went cold = once({&tiles}, out, 220, 2);
        const bool also = decoded() > 0;
        starts(0);
        shown("P10 zstd with 220 MiB free, parts", " " + how(first) + " as nvCOMP starts, then " + how(then) + "; tiles of deflate, two threads, " + how(cold) + (also ? " by nvCOMP" : " by the CPUs"), also && by && first.one && !first.two && then.two && !then.kept);
        for(const Rows* f : {&zstd, &deflate, &tiles}) unlink(f->path.c_str());
        release(out);
    }
    early += freedInUse();
    if(mine(Part1)){
        for(const char* folder : {"/one", "/two"}) mkdir((dir + folder).c_str(), 0700);
        // (one name for two files that differ in codec, values and slices)
        const Rows crops = rowFile("one/same", COMPRESSION_ZSTD, 9, 64), same = rowFile("two/same", COMPRESSION_LZW, 4, 128), cut = rowFile("one/cut", COMPRESSION_ZSTD, 6, 64);
        const Rows other = rowFile("two/other", COMPRESSION_LZW, 5, 64);
        struct stat is;
        if(stat(cut.path.c_str(), &is) || truncate(cut.path.c_str(), is.st_size*2/3)){ std::printf("FAIL no file cut short\n"); return 1; }
        TiffInfo info;
        const bool isCut = getTiffInfo(cut.path.c_str(), info) == 2 && info.z > 1 && info.z < 6;
        struct Ask { const Rows* f; uint64_t from, to; };
        std::vector<Ask> asks;
        for(uint64_t k = 0; k < 8; k++){
            asks.push_back({&crops, k, k + 1 + k%2});
            if(k == 1) asks.push_back({&same, 1, 3});
            if(k == 3) asks.push_back({&cut, 0, info.z});
            if(k == 5) asks.push_back({&other, 0, 5});
            if(k == 6) asks.push_back({&cut, info.z - 1, info.z});
            if(k == 6) asks.push_back({&same, 0, 4});
        }
        Ptr out = 0;
        output(out, 40*MiB);
        auto batch = [&](const std::vector<Ask> &a, const bool wholeCut, const bool first){
            std::vector<GpuTiffRead> reads;
            uint64_t at = 0;
            for(const Ask &q : a){ reads.push_back(GpuTiffRead{q.f->path, {q.from, q.to}, (void*)(uintptr_t)(out + at)}); at += (q.to - q.from)*x*y*2; }
            if(wholeCut) reads.insert(first ? reads.begin() : reads.end(), GpuTiffRead{cut.path, {}, (void*)(uintptr_t)(out + at)});
            std::memset((void*)out, 1, 40*MiB);
            e.clear();
            if(gpuReadTiff(reads, false, nullptr, 1, e)) return false;
            at = 0;
            for(const Ask &q : a){ const size_t n = (q.to - q.from)*x*y*2; if(std::memcmp((void*)(uintptr_t)(out + at), q.f->v.data() + q.from*x*y, n)) wrong += " read " + std::to_string(&q - a.data()) + " wrong"; at += n; }
            return true;
        };
        // (each read's file is opened to plan it and to read it; besides, once in all. It was once more for each read)
        std::string seen;
        bool once1 = true;
        const std::pair<const Rows*, int> readsOf[] = {{&crops, 8}, {&same, 2}, {&cut, 2}, {&other, 1}};
        for(const auto &q : readsOf){
            counted = q.first->path;
            opens = 0;
            if(!batch(asks, false, false)) wrong += " failed: " + e;
            seen += (seen.empty() ? " " : ", ") + std::to_string(opens) + " for " + std::to_string(q.second);
            once1 = once1 && opens > 0 && opens <= 2*q.second + 1 + (q.first == &cut);   // (a file cut short is looked at twice)
        }
        counted.clear();
        shown("P0 a batch of 13 reads of 4 files, opens of each for its reads", seen, once1 && isCut);
        std::string says;
        bool refusedBoth = true;
        for(const bool first : {true, false}){ refusedBoth = !batch(asks, true, first) && e.find("cut short") != std::string::npos && refusedBoth; says += " " + e.substr(0, 200); }
        shown("P0 the same with a read of the whole of the file cut short, first or last, fails", refusedBoth ? "" : says, refusedBoth);
        for(const Rows* f : {&crops, &same, &cut, &other}) unlink(f->path.c_str());
        for(const char* folder : {"/one", "/two"}) rmdir((dir + folder).c_str());
        release(out);
    }
    early += freedInUse();
    if(mine(Part1)){
        // (16 MiB a strip, a few of them stored. A context that nvCOMP has not started in for each read, of which no more is told than another's failed
        // start leaves behind)
        const Rows wide = rowFile("gpupartswide", COMPRESSION_ZSTD, 128, 16*512, 0, 16);
        std::string seen, was;
        const auto reset = (void(*)())fn("fake_reset");
        int gpu = 0;
        for(uint64_t mb = 118; mb <= 198; mb += 4){
            Ptr out = 0;
            early += freedInUse();
            reset();
            output(out, 128*MiB);
            last(5440*1024);
            hooks("nvstart:0,startlost:0");
            const Went w = once({&wide}, out, mb, 2);
            hooks("");
            last(0);
            gpu += !w.cpu;
            // (the page of the library's smallest buffers stays)
            if(w.kept > 2*MiB) wrong += " " + std::to_string(w.kept >> 10) + " KiB kept with " + std::to_string(mb) + " MiB free;";
            if(how(w) != was) seen += (was.empty() ? " " : ", ") + how(w) + " from " + std::to_string(mb);
            was = how(w);
        }
        early += freedInUse();
        reset();
        shown("P12 zstd strips of 16 MiB, nvCOMP found not to start as the first part is sent, parts with so much free", seen, gpu > 0);
        unlink(wide.path.c_str());
    }
    if(mine(Part1)){
        struct Near { const char* what; int codec; uint32_t rows; uint64_t from, to, step; };
        for(const Near &q : {Near{"LZW, 256 MiB", COMPRESSION_LZW, 64, 200, 800, 12}, Near{"zstd, 256 MiB in strips of 32 KiB", COMPRESSION_ZSTD, 16, 400, 2000, 32}}){
            const Rows f = rowFile("gpupartsnear", q.codec, 256, q.rows);
            Ptr out = 0;
            output(out, 256*MiB);
            once({&f}, out, 6000, 2);
            std::string seen;
            int smaller = 0;
            for(refusals = 0; refusals < 3; refusals++){
                std::string was;
                for(uint64_t mb = q.from; mb <= q.to; mb += fine ? q.step : 3*q.step){
                    // (of the read as planned only how it goes is asked, not its values)
                    const Went planned = refusals ? memoryOnly([&]{ return once({&f}, out, mb, 2); }) : Went{};
                    const Went w = once({&f}, out, mb, 2, nullptr, false, refusals ? 0 : -1);
                    smaller += refusals == 2 && !planned.two && w.two;
                    if((w.one || w.two) && w.kept) wrong += " " + std::to_string(w.kept >> 10) + " KiB kept with " + std::to_string(mb) + " MiB free;";
                    const std::string is = how(w);
                    if(is != was) seen += (was.empty() ? !refusals ? " " : "; " + std::to_string(refusals) + " refused: " : ", ") + is + " from " + std::to_string(mb);
                    was = is;
                }
            }
            refusals = 1;
            shown(std::string("P13 ") + q.what + ", parts with so much free", seen, smaller == 0);
            release(out);
            unlink(f.path.c_str());
        }
    }
    // (P11: in brackets the same read with CPPTIFF_GPU_STRICT=1, which goes as planned, or one part at a time where a buffer is refused: where it goes
    // as planned the read must do just as it does, and keep as much. Parts are cut by a twentieth and by whole strips, so that one may be over where
    // the free memory is just enough for fewer; two go at a time there all the same)
    if(mine(Part2)){
        const Rows z32 = rowFile("gpuparts32", COMPRESSION_ZSTD, 32, 64), z64 = rowFile("gpuparts64", COMPRESSION_ZSTD, 64, 128), z160 = rowFile("gpuparts160", COMPRESSION_ZSTD, 160, 64), l64 = rowFile("gpupartsl64", COMPRESSION_LZW, 64, 64), l200 = rowFile("gpupartsl200", COMPRESSION_LZW, 200, 64),
                   big = rowFile("gpupartsbig", COMPRESSION_LZW, 144, 72*512, 0, 72);
        Ptr out = 0;
        output(out, 200*MiB);
        once({&z32}, out, 6000, 1);
        struct Sweep { const char* what; const Rows* file; uint64_t from, to; };
        // (0.6 MiB beside the whole ones free, in steps of 1 MiB up to 1 % of it; and with none of the last 7.3 MiB given, by default for two of the
        // files. The values are not looked at)
        work(0);
        values = false;
        besides = 600*1024;
        for(const bool some : {false, true}) for(const Sweep &q : {Sweep{"zstd, 32 MiB", &z32, 80, 260}, Sweep{"zstd, 64 MiB", &z64, 160, 480}, Sweep{"zstd, 160 MiB", &z160, 400, 1200}, Sweep{"LZW, 64 MiB", &l64, 70, 200}, Sweep{"LZW, 200 MiB", &l200, 150, 560}, Sweep{"LZW, two strips of 72 MiB", &big, 140, 420}}){
            if(some && !fine && q.file != &z64 && q.file != &l64) continue;
            std::string seen, was;
            int rank = 0, parts = 0;
            last(some ? 7500*1024 : 0);
            const uint64_t step = std::max<uint64_t>(1, q.from/100);
            std::vector<uint64_t> amounts;
            std::string way;
            for(uint64_t mb = q.from; mb <= q.to; mb += fine ? step : 8*step){
                const std::string is = fine ? "" : how(once({q.file}, out, mb, 1)) + how(once({q.file}, out, mb, 1, nullptr, true));
                if(!amounts.empty() && is != way) for(uint64_t m = mb - 7*step; m < mb; m += step) amounts.push_back(m);
                amounts.push_back(mb);
                way = is;
            }
            uint64_t before = 0;
            int just = 0, twice = 0;
            // (a read goes by the pinned buffers there are too, those that the one before it left, with other memory free: where the two differ both are
            // asked once more, each now after one at the same amount. At a few amounts only: at more it is the read, not what was there)
            for(const uint64_t mb : amounts) for(const bool again : {false, true}){
                const std::string soFar = wrong;
                const Went w = once({q.file}, out, mb, 1);
                // (the next two reads find the buffers there, those of a read refused the bigger ones as any other's: none made, as much held, the driver
                // asked at most once. Only a second one whose parts are planned anew, for what is free by then, makes others, once)
                if(!w.cpu && !w.one && !w.two){
                    const Went two = once({q.file}, out, mb, 1, nullptr, false, -1, true), three = once({q.file}, out, mb, 1, nullptr, false, -1, true);
                    if(two.parts == w.parts && (two.made || two.asked > 1 || two.held != w.held)) wrong += " the second read: " + how(two) + ", " + std::to_string(two.made) + " buffers made, " + std::to_string(two.asked) + " questions, " + std::to_string(two.held >> 20) + " MiB held after " + std::to_string(w.held >> 20) + ", with " + std::to_string(mb) + " MiB free;";
                    if(three.made || three.asked > 1 || three.held != two.held || three.one || three.two || three.cpu) wrong += " the third read: " + how(three) + ", " + std::to_string(three.made) + " buffers made, " + std::to_string(three.asked) + " questions, " + std::to_string(three.held >> 20) + " MiB held after " + std::to_string(two.held >> 20) + ", with " + std::to_string(mb) + " MiB free;";
                }
                const Went s = once({q.file}, out, mb, 1, nullptr, true);
                // (one part at a time, or by the CPU; two, in buffers of just what they need; two as planned, or all in one part)
                const int now = w.cpu || (w.one && w.parts > 1) ? 0 : w.two ? 1 : 2;
                // (near: its parts have no room as planned by the library's count, which takes a page for each of the smallest buffers and leaves the driver
                // some, but do find it, as the strict read shows: two smaller ones at a time are as right)
                auto lacks = [&]{
                    GpuTiffScratch asks;
                    asks.askShort = true;
                    hooks("shortread:0,lzwborrows:0");
                    once({q.file}, out, mb, 1, &asks);
                    hooks("");
                    return asks.isShort;
                };
                const bool near = w.two && !s.one && lacks();
                if(now < std::min(rank, 1)) wrong += " FEWER AT A TIME with " + std::to_string(mb) + " MiB free than with less;";
                if(now && rank && w.parts > parts + 1) wrong += " MORE PARTS with " + std::to_string(mb) + " MiB free than with less;";
                if(now && !(s.one && !w.one && !w.two) && w.asked > std::max(1l, s.asked)) wrong += " " + std::to_string(w.asked) + " questions with " + std::to_string(mb) + " MiB free;";
                if(now && w.refused > s.refused) wrong += " " + std::to_string(w.refused) + " refused with " + std::to_string(mb) + " MiB free;";
                // (4 KiB: two parts at a time go through one buffer, as big as the biggest of all of them)
                if((w.one || w.two) && w.pinned > s.pinned + 4096) wrong += " " + std::to_string(w.pinned >> 20) + " MiB pinned with " + std::to_string(mb) + " MiB free, " + std::to_string(s.pinned >> 20) + " by the strict read;";
                if((now < 2 || w.two) && w.kept) wrong += " " + std::to_string(w.kept >> 10) + " KiB kept with " + std::to_string(mb) + " MiB free;";
                if(!near && (!s.one || (now == 2 && !w.two)) && !w.cpu && (w.parts != s.parts || w.two || w.kept != s.kept || s.one || w.pinned != s.pinned || w.asked != s.asked)) wrong += " NOT AS PLANNED with " + std::to_string(mb) + " MiB free: " + how(s) + ";";
                if(wrong != soFar && !again){ wrong = soFar; twice++; continue; }
                just += w.exact;
                rank = std::max(rank, now);
                parts = now && rank ? std::min(parts ? parts : w.parts, w.parts) : w.parts;
                const std::string is = how(w) + " (" + how(s) + ")";
                if(is != was){ seen += (was.empty() ? " " : " to " + std::to_string(before) + ", ") + is + " from " + std::to_string(mb); was = is; }
                before = mb;
                break;
            }
            last(0);
            if(twice > (int)std::max<size_t>(2, amounts.size()/20)) wrong += " " + std::to_string(twice) + " DIFFER AT FIRST;";
            shown(std::string("P11 ") + q.what + (some ? ", the last 7.3 MiB given to none" : "") + ", " + std::to_string(amounts.size()) + " amounts free, parts", seen + " to " + std::to_string(before) + "; " + std::to_string(just) + " with buffers of the bytes asked, " + std::to_string(twice) + " asked twice", rank == 2 && just > 0);
        }
        work(1);
        values = true;
        besides = 0;
        release(out);
        for(const Rows* f : {&z32, &z64, &z160, &l64, &l200, &big}) unlink(f->path.c_str());
    }
    // (P14: the file of P7. P15 and P16: slices of 1 MiB in strips of 128 KiB)
    if(mine(Part3)) for(const char* codec : {"zstd", "lzw"}){
        const uint64_t z = 256;
        Rows f{dir + "/gpupartsuneven.tif", std::vector<uint16_t>(x*y*z), 0};
        uint32_t noise = 1;
        for(size_t i = 0; i < f.v.size(); i++){
            noise ^= noise << 13; noise ^= noise >> 17; noise ^= noise << 5;
            const size_t s = i/(x*y);
            f.v[i] = (uint16_t)(s < z/3 ? s + i%x/64 : s < 2*z/3 ? (noise & 15) + s : noise);
        }
        if(writeTiffParallelHelper(f.path.c_str(), f.v.data(), 16, "w", x, y, z, 0, false, codec, 1, 0, 1)){ std::printf("FAIL no file\n"); return 1; }
        Ptr out = 0;
        output(out, z*MiB);
        once({&f}, out, 6000, 1);
        std::string seen, was;
        int just = 0;
        bool room = false;
        work(0);
        values = false;
        last(7500*1024);
        const bool z6 = !std::strcmp(codec, "zstd");
        for(uint64_t mb = z6 ? 500 : 180; mb < (z6 ? 1400u : 600u); mb += z6 ? 6 : 2){
            const Went w = once({&f}, out, mb, 1);
            const bool planned = !w.one && !w.two && !w.cpu;
            just += w.exact;
            if((room && !planned) || w.one) wrong += " " + how(w) + " with " + std::to_string(mb) + " MiB free;";
            if(planned && (w.refused || !w.kept)) wrong += " " + std::to_string(w.refused) + " refused, " + std::to_string(w.kept >> 20) + " MiB kept with " + std::to_string(mb) + " MiB free;";
            // (four buffers a slot at most: none made a second time)
            if(w.exact && w.made > 8) wrong += " " + std::to_string(w.made) + " buffers made with " + std::to_string(mb) + " MiB free;";
            room = room || planned;
            if(how(w) != was) seen += (was.empty() ? " " : ", ") + how(w) + " from " + std::to_string(mb);
            was = how(w);
        }
        last(0);
        work(1);
        values = true;
        shown(std::string("P14 ") + codec + ", later parts bigger than the first, the last 7.3 MiB given to none, parts with so much free", seen, room && just > 2);
        release(out);
        unlink(f.path.c_str());
    }
    if(mine(Part3)) for(const bool z : {false, true}){
        const Rows f = rowFile("gpupartsgrows", z ? COMPRESSION_ZSTD : COMPRESSION_LZW, 60, 128), eight = rowFile("gpupartseight", z ? COMPRESSION_ZSTD : COMPRESSION_LZW, 8, 128);
        const std::string name = z ? "zstd" : "LZW";
        Ptr out = 0;
        output(out, 64*MiB);
        once({&f}, out, 6000, 1);
        gpuReleaseTiffBuffers();
        setFree(6000*MiB);
        std::string seen;
        // (one part each, of 40 slices and then 3 % more each time, 1.27 times as many at last)
        const uint64_t slices[] = {40, 41, 42, 44, 45, 46, 48, 49, 51};
        for(int i = 0; i < 9; i++){
            allocs();
            e.clear();
            if(gpuReadTiff({GpuTiffRead{f.path, {0, slices[i]}, (void*)(uintptr_t)out}}, false, nullptr, 1, e) || std::memcmp((void*)out, f.v.data(), slices[i]*MiB)) wrong += " " + std::to_string(slices[i]) + " slices: " + e.substr(0, 160) + ";";
            const long made = allocs();
            seen += " " + std::to_string(made);
            if(i > 0 && i < 8 ? made > 0 : made < 2) wrong += " " + std::to_string(made) + " made for " + std::to_string(slices[i]) + " slices;";
        }
        shown("P15 " + name + ", reads of 40 to 51 slices, each 3 % more than the last: buffers made", seen, true);
        // (what its buffers take of the bytes asked: held after a read with just room for them)
        seen.clear();
        uint64_t need = 0;
        for(besides = 0; !need && besides < 64*MiB; besides += MiB/4){
            const Went w = once({&eight}, out, 0, 1);
            if(!w.cpu && !w.one && !w.two && !w.refused) need = besides;
        }
        int one = 0, just = 0;
        for(besides = need > 2*MiB ? need - 2*MiB : 0; need && besides <= need + need/2; besides += MiB/4){
            GpuTiffScratch asks;
            asks.askShort = true;
            hooks("shortread:0,lzwborrows:0");
            once({&eight}, out, 0, 1, &asks);
            hooks("");
            const Went w = once({&eight}, out, 0, 1);
            // (at need itself the few KiB of its smallest buffer, which share a page that is there, count as lacking: in one part all the same, but not kept)
            const bool fits = w.parts == 1 && !w.cpu && !w.one && !w.two && !w.refused && (w.kept || besides == need);
            one += fits;
            just += w.exact;
            if(besides >= need && (!fits || (asks.isShort && besides > need))) wrong += " " + how(w) + (asks.isShort ? ", short" : "") + " with " + std::to_string(besides >> 10) + " KiB free;";
        }
        besides = 0;
        // (no more than its buffers of the bytes asked, each in whole pages of 2 MiB: 8 MiB decoded, less than that stored, and nvCOMP's)
        shown("P16 " + name + ", 8 MiB, in one part from " + std::to_string(need >> 10) + " KiB free on:", " " + std::to_string(one) + " amounts, " + std::to_string(just) + " of them with buffers of the bytes asked", need && one > 8 && just > 0 && need <= (z ? 48 : 22)*MiB);
        release(out);
        unlink(f.path.c_str());
        unlink(eight.path.c_str());
    }
    // (LZW in strips of 256 KiB, too few for halves, see mayHalve in gpureadtiff.cpp; and of 128 KiB, in two halves with room, whose later reads go in three parts
    // or more, as the free memory cuts them)
    if(mine(Part3)) for(const int kind : {0, 1, 2}){
        const bool z = kind == 1, halves = kind == 2;
        const int codec = z ? COMPRESSION_ZSTD : COMPRESSION_LZW;
        const std::string name = z ? "zstd" : halves ? "LZW in halves" : "LZW";
        const Rows f = rowFile("gpupartsheld", codec, 128, kind ? 64 : 128), big = rowFile("gpupartsheld2", codec, 200, 64);
        Ptr out = 0, out2 = 0;
        output(out, 200*MiB);
        output(out2, 128*MiB);
        const auto frees = (long(*)())fn("fake_frees");
        std::string seen;
        // (the first read in one part with so little beside it that as it ends no more is free than the program leaves: that is the figure the next
        // read plans by. Then reads with what is held)
        const uint64_t takes = once({&f}, out, 6000, 1).kept;
        auto filled = [&](const uint64_t mb){
            const Went w = once({&f}, out, (takes >> 20) + mb, 1);
            if(w.parts != (halves ? 2 : 1) || w.one || !w.kept) wrong += " " + how(w) + " with room for one;";
            setFree(mb*MiB);
            frees();
            return w;
        };
        const Went first = filled(40);
        for(int i = 0; i < 3; i++){
            const Went w = once({&f}, out, 40, 1, nullptr, false, -1, true);
            const long gone = frees();
            if((halves ? w.parts < 2 || w.one || w.two || w.cpu : how(w) != "1") || w.made || gone || w.asked > 1 || w.held != first.held || w.pinned != first.pinned)
                wrong += " read " + std::to_string(i + 2) + ": " + how(w) + ", " + std::to_string(w.made) + " made, " + std::to_string(gone) + " freed, " + std::to_string(w.asked) + " questions, " + std::to_string(w.held >> 20) + " MiB held after " + std::to_string(first.held >> 20) + ";";
            seen += (i ? ", " : " filled ") + how(w);
        }
        // (given back: 40 MiB free, or half of what was held)
        for(const uint64_t mb : {(uint64_t)40, (uint64_t)((first.held - 328*MiB) >> 21)}){
            filled(40);
            gpuReleaseTiffBuffers();
            setFree(mb*MiB);
            const Went w = once({&f}, out, mb, 1, nullptr, false, -1, true);
            if(!w.cpu && w.parts < 2) wrong += " given back;";
            seen += "; given back, " + std::to_string(mb) + " MiB free: " + how(w);
        }
        // (a stack that the buffers held do not hold in one part)
        {
            filled(40);
            const Went w = once({&big}, out, 40, 1, nullptr, false, -1, true);
            if(w.one || w.parts < 2 || w.refused) wrong += " another stack: " + std::to_string(w.refused) + " refused;";
            seen += "; one of 200 MiB: " + how(w);
        }
        // (one that takes more in all than a slot's buffers hold, in two parts: each fits its own)
        if(!kind){
            const Rows more = rowFile("gpupartsheld3", codec, 400, 64, 0, 1, true);
            Ptr out3 = 0;
            output(out3, 400*MiB);
            // (which take its parts as the free memory cuts them too: in those, as each fills the GPU, see P37)
            // (2,100 MiB free: enough for the parts of plenty, and what is left after the read for smaller ones alone, by which the next read plans)
            const Went two = memoryOnly([&]{ return once({&more}, out3, 2100, 1); });
            setFree(40*MiB);
            const Went w = memoryOnly([&]{ return once({&more}, out3, 40, 1, nullptr, false, -1, true); });
            if(how(two) != "2" || how(w) != "7" || w.made || w.held != two.held) wrong += " 400 MiB in two parts;";
            seen += "; one of 400 MiB: " + how(two) + ", filled " + how(w) + ", " + std::to_string(w.made) + " made";
            release(out3);
            unlink(more.path.c_str());
        }
        shown("P17 " + name + ", 128 MiB, read with room and once more, memory", seen, true);
        // (buffers of two parts held, and a stack that packs well, whose one part the pinned buffer holds and the GPU's buffers do not, but its parts as cut)
        if(!kind){
            const Rows flat = rowFile("gpupartsflat", codec, 160, 64, 0, 1, true);
            const Went two = once({&big}, out, 600, 1);
            setFree(40*MiB);
            frees();
            const Went w = once({&flat}, out, 40, 1, nullptr, false, -1, true);
            const long gone = frees();
            shown("P21 " + name + ", 200 MiB read in " + how(two) + " parts, then with 40 MiB free 160 MiB that pack well", " " + how(w) + ", " + std::to_string(w.made) + " made, " + std::to_string(gone) + " freed, " + std::to_string(w.asked) + " questions",
                  two.parts > 2 && how(two) == std::to_string(two.parts) && w.parts > 1 && how(w) == std::to_string(w.parts) && !w.made && !gone && w.asked <= 1 && w.held == two.held);
            unlink(flat.path.c_str());
        }
        seen.clear();
        std::string was;
        bool one = false, whole = false;
        // (the values where reads go another way than with less free)
        for(uint64_t mb = z ? 520 : 180; mb < (z ? 1100u : 400u); mb += 4) for(const uint64_t keeps : {(uint64_t)0, (uint64_t)7500*1024}){
            last(keeps);
            const Went w = memoryOnly([&]{ return once({&f}, out, mb, 1); });
            if(how(w) != was && how(once({&f}, out, mb, 1)) != how(w)) wrong += " " + how(w) + " only without the strips' work with " + std::to_string(mb) + " MiB free;";
            last(0);
            // (halves: in one part still where one has room and they, of more buffers and so more whole pages, have not)
            const bool now = how(w) == "1" || how(w) == "1 exact" || (halves && (how(w) == "2" || how(w) == "2 exact"));
            if(w.refused || w.one || (one && !now)) wrong += " " + how(w) + ", " + std::to_string(w.refused) + " refused with " + std::to_string(mb) + " MiB free;";
            one = one || now;
            whole = whole || w.parts == 1;
            if(how(w) != was) seen += (was.empty() ? " " : ", ") + how(w) + " from " + std::to_string(mb);
            was = how(w);
        }
        last(300*MiB);
        const Went less = once({&f}, out, z ? 790 : 350, 1);
        last(0);
        if(!less.refused || less.kept || how(less) == "1") wrong += " the driver gives less;";
        shown("P18 " + name + ", 128 MiB, a first read, parts with so much free", seen + "; 300 MiB of it given to none: " + how(less) + ", " + std::to_string(less.refused) + " refused", one && whole);
        seen.clear();
        for(int i = 0; i < 4; i++){
            filled(40);
            refused();
            std::memset((void*)out, 1, 128*MiB);
            std::memset((void*)out2, 1, 128*MiB);
            std::string e1, e2;
            int r1 = 1, r2 = 1;
            std::thread t([&]{ setCtx(ctx); r1 = gpuReadTiff({GpuTiffRead{f.path, {}, (void*)(uintptr_t)out2}}, false, nullptr, 1, e1); });
            r2 = gpuReadTiff({GpuTiffRead{f.path, {}, (void*)(uintptr_t)out}}, false, nullptr, 1, e2);
            t.join();
            if(r1 || r2 || std::memcmp((void*)out, f.v.data(), 128*MiB) || std::memcmp((void*)out2, f.v.data(), 128*MiB)) wrong += " " + e1 + e2 + ";";
            seen += " " + std::to_string(refused());
        }
        shown("P19 " + name + ", two reads at once, four times, refused", seen, true);
        release(out);
        release(out2);
        unlink(f.path.c_str());
        unlink(big.path.c_str());
    }
    if(mine(Part4)){
        const Rows small = rowFile("gpupartssmall", COMPRESSION_LZW, 64, 64), f = rowFile("gpupartsheld", COMPRESSION_LZW, 128, 64), flat = rowFile("gpupartsflat", COMPRESSION_LZW, 160, 64, 0, 1, true);
        Ptr out = 0, block = 0;
        output(out, 160*MiB);
        // (P22: the plan of plenty is made where its parts may do only, not to find that they do not)
        for(const bool z : {false, true}){
            const Rows many = rowFile("gpupartsmany", z ? COMPRESSION_ZSTD : COMPRESSION_LZW, 128, 2);
            memoryOnly([&]{ return once({&many}, out, 6000, 1); });
            std::string seen;
            int cut = 0;
            for(const uint64_t mb : z ? std::vector<uint64_t>{120, 150, 200, 300, 420} : std::vector<uint64_t>{40, 60, 80, 120, 150}){
                const Went cold = memoryOnly([&]{ return once({&many}, out, mb, 1); }), next = memoryOnly([&]{ return once({&many}, out, mb, 1, nullptr, false, -1, true); });
                cut += cold.parts > 1 && next.parts > 1;
                if(cold.plans != 1 || next.plans != 1) wrong += " " + std::to_string(cold.plans) + " and " + std::to_string(next.plans) + " with " + std::to_string(mb) + " MiB free;";
                seen += (seen.empty() ? " " : ", ") + how(cold) + " and " + how(next) + " with " + std::to_string(mb);
            }
            // (and with the buffers of 96 MiB held, which its parts as cut fit and that of plenty does not: from the second read on, when the figure kept
            // is right. zstd with so much free that its need of nvCOMP's temporary memory leaves it to this check)
            const uint64_t mb = z ? 400 : 200;
            const Rows few = rowFile("gpupartsfew", z ? COMPRESSION_ZSTD : COMPRESSION_LZW, 96, 2);
            memoryOnly([&]{ return once({&few}, out, 6000, 1); });
            setFree(mb*MiB);
            memoryOnly([&]{ return once({&many}, out, mb, 1, nullptr, false, -1, true); });
            const Went held = memoryOnly([&]{ return once({&many}, out, mb, 1, nullptr, false, -1, true); });
            if(held.plans != 1 || held.parts < 2 || held.made) wrong += " " + std::to_string(held.plans) + " with buffers held;";
            seen += ", " + how(held) + " with buffers held";
            unlink(few.path.c_str());
            shown(std::string("P22 ") + (z ? "zstd" : "LZW") + ", 128 MiB in 32,768 strips, parts planned once in a first read and in the next, MiB free", seen, cut == 5);
            unlink(many.path.c_str());
        }
        std::string seen, was;
        // (P23)
        {
            const Rows raw = rowFile("gpupartsraw", COMPRESSION_NONE, 96, 64);
            for(const uint64_t mb : {120, 160, 200, 300, 400}){
                const Went w = once({&raw}, out, mb, 1);
                if(w.parts != 2 || w.one || w.two || w.plans != 1) wrong += " " + how(w) + " with " + std::to_string(mb) + " MiB free;";
                seen += (seen.empty() ? " " : ", ") + how(w) + " with " + std::to_string(mb);
            }
            shown("P23 96 MiB stored as they are, parts with so much free", seen, true);
            unlink(raw.path.c_str());
        }
        // (PROFILE)
        {
            const Rows raw = rowFile("gpupartsraw", COMPRESSION_NONE, 96, 64);
            const std::string to = dir + "/gpupartsprofile.tif";
            for(const char* const value : {(const char*)nullptr, "", "0", "1", "on"}){
                const bool on = value && *value && std::strcmp(value, "0");
                for(const uint64_t mb : {4000, 60}){
                    setFree(ease);
                    gpuReleaseTiffBuffers();
                    setFree(mb*MiB);
                    if(value) setenv("CPPTIFF_GPU_PROFILE", value, 1);
                    else unsetenv("CPPTIFF_GPU_PROFILE");
                    bool read = false, written = false;
                    std::string e1, e2;
                    const std::string text = printed([&]{ read = askedRead({GpuTiffRead{raw.path, {}, (void*)(uintptr_t)out}}, false, nullptr, 1, e1) == 0; }),
                                      wrote = printed([&]{ written = gpuWriteTiff(to.c_str(), (void*)(uintptr_t)out, x, y, 96, 16, 1, 1, "none", "w", false, 0, nullptr, 1, e2) == 0; });
                    unsetenv("CPPTIFF_GPU_PROFILE");
                    const bool times = text.find("cpp-tiff GPU read: ") != std::string::npos, memory = text.find("cpptiff GPU memory: ") != std::string::npos,
                               writes = wrote.find("cpptiff GPU write ") != std::string::npos;
                    const std::string with = std::string(!value ? "unset" : *value ? value : "empty") + " and " + std::to_string(mb) + " MiB free";
                    if(!read || !written) wrong += " failed with " + with + ": " + e1 + e2 + ";";
                    if(on ? !times || !memory || !writes : !text.empty() || !wrote.empty())
                        wrong += " with " + with + " said: " + (times ? "the read's times, " : "") + (memory ? "its memory, " : "") + (writes ? "the write's times" : "") + ";";
                    seen += (seen.empty() ? " " : ", ") + with + " " + std::to_string((int)times) + std::to_string((int)memory) + std::to_string((int)writes);
                }
            }
            shown("PROFILE the lines of a read and a write (the read's times, its memory, the write's) with CPPTIFF_GPU_PROFILE", seen, true);
            unlink(raw.path.c_str());
            unlink(to.c_str());
        }
        // (P24, P25: a read of f with the buffers of another held, and mb MiB free beside them)
        auto after = [&](const Rows &held, const uint64_t mb){
            return memoryOnly([&]{
                once({&held}, out, 6000, 1);
                setFree(mb*MiB);
                return once({&f}, out, mb, 1, nullptr, false, -1, true);
            });
        };
        auto swept = [&](const char* what, const Rows &held, const uint64_t from, const uint64_t to, const uint64_t step, const bool Went::*gone){
            seen.clear();
            was.clear();
            bool done = false, first = false;
            for(uint64_t mb = from; mb <= to; mb += step){
                const Went w = after(held, mb);
                first = first || w.*gone;
                if(w.refused || w.one || w.cpu || (done && w.*gone)) wrong += " " + how(w) + ", " + std::to_string(w.refused) + " refused with " + std::to_string(mb) + " MiB free;";
                done = done || !(w.*gone);
                if(how(w) != was) seen += (was.empty() ? " " : ", ") + how(w) + " from " + std::to_string(mb);
                was = how(w);
            }
            shown(what, seen, first && done);
        };
        swept("P24 LZW, 128 MiB, the buffers of 64 MiB held, never two at a time with more free than where it goes as planned", small, 88, 200, 4, &Went::two);
        swept("P25 LZW, 128 MiB, the buffers of 160 MiB that pack well held, never of the bytes asked with more free than where there is room for a quarter more", flat, 52, 332, 14, &Went::exact);
        // (P26: the buffers of 128 MiB held, read in one part or in two halves, 40 MiB free, a block of its need lent)
        for(const bool halves : {false, true}){
            const Rows f = rowFile("gpupartslent", COMPRESSION_LZW, 128, halves ? 64 : 128);
            const uint64_t takes = once({&f}, out, 6000, 1).kept;
            const Went one = once({&f}, out, (takes >> 20) + 40, 1);
            output(block, 400*MiB);
            setFree(40*MiB);
            GpuTiffScratch s;
            s.base = (void*)(uintptr_t)block;
            s.bytes = 400*MiB;
            const Went lent = once({&f}, out, 40, 1, &s, false, -1, true);
            const Went none = once({&f}, out, 40, 1, nullptr, false, -1, true);
            shown("P26 LZW, 128 MiB, buffers held for it in " + how(one) + (one.parts == 1 ? " part" : " parts") + ", with a block lent", " " + how(lent) + ", " + std::to_string(s.used >> 20) + " of " + std::to_string(s.needed >> 20) + " MiB used, without one " + how(none),
                  one.parts == (halves ? 2 : 1) && lent.parts > 1 && !lent.one && !lent.made && s.used > MiB && s.used <= s.needed && s.needed <= s.bytes && (halves ? none.parts > 1 && !none.one && !none.cpu : how(none) == "1") && !none.made);
            release(block);
            unlink(f.path.c_str());
        }
        // (P27: 78 MiB is what the library keeps free for nvCOMP's start on a GPU of as many multiprocessors as the stand-in's)
        const char* const nv = std::getenv("CPPTIFF_NVCOMP_LIBRARY");
        void* const nvcomp = nv ? dlopen(nv, RTLD_NOW) : nullptr;
        const auto starts = nvcomp ? (void(*)(size_t))dlsym(nvcomp, "fake_start") : nullptr;
        const auto reset = (void(*)())fn("fake_reset");
        if(!starts){ std::printf("FAIL no stand-in for nvCOMP\n"); return 1; }
        {
            const Rows zstd = rowFile("gpupartsstart", COMPRESSION_ZSTD, 128, 64);
            seen.clear();
            was.clear();
            bool planned = false, exact = false, eased = false;
            for(uint64_t mb = 714; mb <= 910; mb += mb == 750 ? 126 : 2){
                early += freedInUse();
                reset();
                starts(78*MiB);
                output(out, 160*MiB);
                const Went w = memoryOnly([&]{
                    once({&small}, out, 6000, 1);
                    last(7500*1024);
                    const Went r = once({&zstd}, out, mb, 1);
                    last(0);
                    return r;
                });
                const bool now = !w.one && !w.two && !w.cpu;
                if(w.refused || (planned && !now) || (eased && w.exact)) wrong += " " + how(w) + ", " + std::to_string(w.refused) + " refused with " + std::to_string(mb) + " MiB free;";
                planned = planned || now;
                exact = exact || (now && w.exact);
                eased = eased || (now && !w.exact);
                if(how(w) != was) seen += (was.empty() ? " " : ", ") + how(w) + " from " + std::to_string(mb);
                was = how(w);
            }
            starts(0);
            shown("P27 zstd, 128 MiB, the read that starts nvCOMP, the last 7.3 MiB given to none, parts with so much free", seen, exact && eased);
            unlink(zstd.path.c_str());
        }
        release(out);
        for(const Rows* r : {&small, &f, &flat}) unlink(r->path.c_str());
    }
    if(mine(Part0)){
        // (P30)
        Ptr out = 0;
        std::string seen;
        struct Halves { const char* name; int codec; uint64_t z; uint32_t rows; bool halved; };
        using namespace ctcuda;
        const auto least = [&](const int kind){ return halfLeast[kind]*2/MiB; };
        for(const Halves &q : {Halves{"deflate, 250 MiB", COMPRESSION_ADOBE_DEFLATE, 250, 32, true}, Halves{"deflate, 256 MiB", COMPRESSION_ADOBE_DEFLATE, 256, 32, true},
                               Halves{"deflate, the least", COMPRESSION_ADOBE_DEFLATE, least(Deflate), 32, true}, Halves{"deflate, less", COMPRESSION_ADOBE_DEFLATE, least(Deflate) - 8, 32, false},
                               Halves{"deflate in strips of 1 MiB, 250 MiB", COMPRESSION_ADOBE_DEFLATE, 250, 512, false},
                               Halves{"deflate, slices of three strips and a fifth of one, 250 MiB", COMPRESSION_ADOBE_DEFLATE, 250, 160, false}, Halves{"LZW, 250 MiB", COMPRESSION_LZW, 250, 32, true},
                               Halves{"LZW, the least", COMPRESSION_LZW, least(NCodecs), 32, true}, Halves{"LZW, 288 MiB", COMPRESSION_LZW, 288, 32, true},
                               Halves{"LZW, 352 MiB", COMPRESSION_LZW, 352, 32, halfRest > 96*MiB}, Halves{"deflate, 352 MiB", COMPRESSION_ADOBE_DEFLATE, 352, 32, halfRest > 96*MiB}, Halves{"zstd, 250 MiB", COMPRESSION_ZSTD, 250, 32, false},
                               Halves{"zstd, 288 MiB", COMPRESSION_ZSTD, 288, 32, false}, Halves{"zstd, 320 MiB", COMPRESSION_ZSTD, 320, 32, false}}){
            const Rows many = rowFile("gpupartshalf", q.codec, q.z, q.rows);
            output(out, q.z*MiB);
            memoryOnly([&]{ return once({&many}, out, 6000, 1); });
            const Went plenty = memoryOnly([&]{ return once({&many}, out, 6000, 1); });
            // (the border: what the buffers take, and eight times the biggest part, of the whole stack or of 256 MiB)
            const uint64_t keeps = (plenty.kept + MiB - 1)/MiB, border = keeps + 8*std::min<uint64_t>(q.z, 256) + 2;
            seen = " " + how(plenty) + " with plenty";
            if(plenty.parts != (q.z < 256 ? 1 : 2)) wrong += " with plenty;";
            // (from the bytes asked, without a quarter more, where so little cuts the stack into no more than two parts)
            std::vector<uint64_t> amounts = {keeps + 2*q.z, border - 64, border, border + 64, 2*border};
            if(q.z < 150) amounts.insert(amounts.begin(), keeps*9/10);
            for(const uint64_t mb : amounts){
                const bool halved = q.halved && mb < border && (plenty.parts == 1 || mb*5/32 > 256);   // (else its buffers do not hold the parts of plenty, see P34)
                const Went one = memoryOnly([&]{ return once({&many}, out, mb, 1); });
                bool right = one.kept <= plenty.kept + 8*MiB && (halved ? one.parts == 2 && one.limit <= (q.z/2 + 1)*MiB : one.parts <= plenty.parts && (one.parts == 1 || one.limit > (q.z/2 + 1)*MiB));
                right = right && (mb < border || (one.kept == plenty.kept && one.made == plenty.made && one.asked == plenty.asked));
                std::string all;
                for(int k = 2; k <= 10; k++){
                    const Went w = k == 5 ? once({&many}, out, mb, 1, nullptr, false, -1, true) : memoryOnly([&]{ return once({&many}, out, mb, 1, nullptr, false, -1, true); });
                    if(halved) right = right && w.ok && w.parts >= 2 && w.limit <= (q.z/2 + 1)*MiB && !w.made && w.asked <= 1 && !w.one && !w.two && w.held == one.held;
                    all += " " + how(w) + (w.made ? "+" + std::to_string(w.made) : "");
                }
                if(halved){
                    setFree(6000*MiB);
                    memoryOnly([&]{ return once({&many}, out, mb, 1, nullptr, false, -1, true); });
                    const Went more = memoryOnly([&]{ return once({&many}, out, mb, 1, nullptr, false, -1, true); });
                    right = right && more.parts == 2 && !more.made && more.held == one.held;
                    all += ", with plenty " + how(more);
                }
                if(!right) wrong += " with " + std::to_string(mb) + " MiB free;";
                seen += "; " + how(one) + (halved ? " halves" : "") + all + " with " + std::to_string(mb);
            }
            shown(std::string("P30 ") + q.name + ", ten reads, parts (+ buffers made), MiB free", seen, true);
            release(out);
            unlink(many.path.c_str());
        }
    }
    if(mine(Part4)){
        // (P34. An eighth of the free memory cuts the first read; the buffers it makes, a quarter bigger, do not hold 256 MiB below 1,638 MiB free)
        const Rows small = rowFile("gpupartssmall", COMPRESSION_LZW, 64, 64);
        Ptr out = 0;
        std::string seen;
        setenv("CPPTIFF_GPU_TEST_FAIL", "halfcpus:5", 1);
        struct Cut { const char* name; int codec; uint64_t z; int threads; bool flat; };
        for(const Cut &q : {Cut{"deflate, 256 MiB, 1 thread", COMPRESSION_ADOBE_DEFLATE, 256, 1, false}, Cut{"LZW, 256 MiB, 1 thread", COMPRESSION_LZW, 256, 1, false}, Cut{"LZW of 1/20, 256 MiB, 1 thread", COMPRESSION_LZW, 256, 1, true},
                            Cut{"LZW, 288 MiB, 5 threads", COMPRESSION_LZW, 288, 5, false},
                            Cut{"zstd, 288 MiB, 5 threads", COMPRESSION_ZSTD, 288, 5, false}}){
            const Rows many = rowFile("gpupartscut", q.codec, q.z, 32, 0, 1, q.flat);
            output(out, q.z*MiB);
            memoryOnly([&]{ return once({&many}, out, 6000, q.threads); });
            seen.clear();
            for(const uint64_t mb : {1400, 1500, 1600}){
                // (zstd with 1,400 MiB free: short of memory, which goes two parts at a time and holds no buffers after it, so that each read makes its 8 again)
                const bool isShort = q.codec == COMPRESSION_ZSTD && mb == 1400;
                Went w = memoryOnly([&]{ return once({&many}, out, mb, q.threads); });
                const uint64_t bare = w.held - w.kept;
                // (zstd otherwise in halves, whose buffers its later reads take again; and LZW that compresses well, whose buffers leave an eighth above a half)
                const bool halved = (q.codec == COMPRESSION_ZSTD && !isShort) || q.flat;
                bool right = w.two == isShort && !w.one && w.parts == (isShort ? 3 : 2) && (halved ? w.limit >= q.z/2*MiB && w.limit <= (q.z/2 + 1)*MiB : w.limit/MiB == mb/8);
                const uint64_t held = w.held;
                seen += (seen.empty() ? " " : "; ") + how(w) + "/" + std::to_string(w.limit/MiB);
                for(int k = 2; k <= 5; k++){
                    const uint64_t cut = (mb*MiB - (w.held - bare))/8;
                    w = memoryOnly([&]{ return once({&many}, out, mb, q.threads, nullptr, false, -1, true); });
                    right = right && w.ok && (isShort ? w.two && !w.one && w.parts <= 3 && w.limit/MiB == mb/8 && w.made <= 8 : halved ? w.parts == 2 && w.limit >= q.z/2*MiB && w.limit <= (q.z/2 + 1)*MiB && !w.made && w.held == held : w.limit <= cut + MiB && cut <= w.limit + MiB);
                    seen += " " + how(w) + "/" + std::to_string(w.limit/MiB) + (w.made ? "+" + std::to_string(w.made) : "");
                }
                seen += " with " + std::to_string(mb);
                if(!right) wrong += " with " + std::to_string(mb) + " MiB free;";
            }
            // (the first read of a stack that goes in halves, below 2,048 MiB free as its buffers, a quarter bigger, would hold the parts of plenty, but not where
            // a read of another file left buffers, which do not take it)
            if(q.codec == COMPRESSION_ADOBE_DEFLATE) for(const uint64_t mb : {1800, 2000, 2200, 2400}){
                const Went alone = memoryOnly([&]{ return once({&many}, out, mb, q.threads); });
                memoryOnly([&]{ return once({&small}, out, 6000, q.threads); });
                setFree(mb*MiB);
                const Went w = memoryOnly([&]{ return once({&many}, out, mb, q.threads, nullptr, false, -1, true); });
                seen += "; " + how(alone) + "/" + std::to_string(alone.limit/MiB) + ", with another file's buffers held " + how(w) + "/" + std::to_string(w.limit/MiB) + " with " + std::to_string(mb);
                if(!w.ok || !w.made || w.parts != 2 || w.limit <= (q.z/2 + 1)*MiB || alone.parts != 2 || alone.limit > (q.z/2 + 1)*MiB) wrong += " with " + std::to_string(mb) + " MiB free and another file's buffers held;";
            }
            // (parts of plenty that nvCOMP cannot size, which the read does not take: as the free memory cuts it, and no failure)
            if(q.codec == COMPRESSION_ADOBE_DEFLATE){
                setenv("FAKE_SIZE_MOST", std::to_string(240*MiB).c_str(), 1);
                const Went w = once({&many}, out, 1500, q.threads);
                unsetenv("FAKE_SIZE_MOST");
                seen += "; " + how(w) + "/" + std::to_string(w.limit/MiB) + " with 1500 where nvCOMP sizes no part above 240 MiB";
                if(!w.ok || w.parts != 2 || w.limit/MiB != 1500/8) wrong += " where nvCOMP sizes no part of plenty;";
            }
            // (a later read whose buffers held, those of a bigger file's read, take its halves and the parts of plenty: halves, where the free memory cuts it. The bigger file is
            // read with so little free that its buffers leave less than the parts of plenty ask for: a read whose buffers fit goes by the figure from before)
            if(q.codec == COMPRESSION_ZSTD){
                const Rows more = rowFile("gpupartsmore", q.codec, 400, 32);
                release(out);
                output(out, 400*MiB);
                for(const uint64_t mb : {2800, 3000}){
                    const Went first = memoryOnly([&]{ return once({&more}, out, mb, q.threads); });
                    memoryOnly([&]{ return once({&many}, out, mb, q.threads, nullptr, false, -1, true); });
                    const Went w = memoryOnly([&]{ return once({&many}, out, mb, q.threads, nullptr, false, -1, true); });
                    seen += "; with the buffers of 400 MiB in " + how(first) + "/" + std::to_string(first.limit/MiB) + " held " + how(w) + "/" + std::to_string(w.limit/MiB) + " with " + std::to_string(mb);
                    if(!w.ok || first.parts != 2 || w.parts != 2 || w.made || w.limit > (q.z/2 + 1)*MiB || w.held != first.held) wrong += " with a bigger file's buffers held, " + std::to_string(mb) + " MiB free;";
                }
                unlink(more.path.c_str());
            }
            shown(std::string("P34 ") + q.name + ", five reads, parts/the most MiB of one (+ buffers made), MiB free", seen, true);
            release(out);
            unlink(many.path.c_str());
        }
        // (and of LZW in 768 strips of 342 KiB, where an eighth of what the first read leaves is less than a half, but holds less than 4 strips for each multiprocessor,
        // with which a later read keeps no three parts: halves too)
        {
            const Rows many = rowFile("gpupartscut", COMPRESSION_LZW, 256, 171, 0, 1, true);
            output(out, 256*MiB);
            memoryOnly([&]{ return once({&many}, out, 6000, 1); });
            seen.clear();
            for(int k = 0; k < 5; k++){
                const Went w = memoryOnly([&]{ return once({&many}, out, 1100, 1, nullptr, false, -1, k > 0); });
                seen += " " + how(w) + "/" + std::to_string(w.limit/MiB) + (w.made ? "+" + std::to_string(w.made) : "");
                if(!w.ok || w.two || w.one || w.parts != 2 || w.limit < 128*MiB || w.limit > 130*MiB || (k > 0 && w.made)) wrong += " in read " + std::to_string(k + 1) + ";";
            }
            shown("P34 LZW of 1/20 in strips of 171 rows, 256 MiB, 1 thread, five reads with 1100 MiB free, parts/the most MiB of one (+ buffers made)", seen, true);
            release(out);
            unlink(many.path.c_str());
        }
        hooks("");
        // (P35. The least free memory with which the first read of 128 MiB of zstd goes in one part, to the MiB, and the 24 amounts below it. The last
        // two may be planned in vain: laid out, the compressed strips' alignment takes them over a page of 2 MiB, which the look at parts only cut does not count)
        {
            seen.clear();
            const Rows many = rowFile("gpupartsnear", COMPRESSION_ZSTD, 128, 32);
            output(out, 128*MiB);
            const auto first = [&](const uint64_t mb){ return memoryOnly([&]{ return once({&many}, out, mb, 1); }); };
            uint64_t less = 500, enough = 1000;
            const Went below = first(less), above = first(enough);
            while(enough - less > 1){
                const uint64_t mb = (less + enough)/2;
                (first(mb).parts == 1 ? enough : less) = mb;
            }
            int vain = 0;
            for(uint64_t mb = enough - 24; mb < enough; mb++){
                const Went w = first(mb);
                vain += mb < enough - 2 && w.plans > below.plans;
                if(!w.ok || w.parts == 1) wrong += " with " + std::to_string(mb) + " MiB free;";
                seen += " " + std::to_string(w.plans);
            }
            shown("P35 zstd, 128 MiB, 1 thread, a first read in one part from " + std::to_string(enough) + " MiB free on, planned " + std::to_string(above.plans) + " times with 1000 and " + std::to_string(below.plans) + " with 500; with 24 to 1 MiB less than it takes", seen, below.parts > 1 && above.parts == 1 && !vain);
            release(out);
            unlink(many.path.c_str());
        }
        unlink(small.path.c_str());
    }
    if(mine(Part0)){
        const auto frees = (long(*)())fn("fake_frees");
        Ptr out = 0;
        output(out, 320*MiB);
        // (what the slots hold: the buffers of a zstd stack in two parts, the first of so many MiB. It takes all four of each slot)
        // (then: and those of LZW stacks in two parts, the first of so many MiB, bigger but for nvCOMP's memory, which stays)
        struct Case { const char* what; int codec; uint64_t z; uint32_t rows; int threads; uint64_t first, second; int parts; uint64_t then = 0; };
        const Rows shape[] = {rowFile("gpupartsslots", COMPRESSION_ZSTD, 280, 64), rowFile("gpupartsslots2", COMPRESSION_ZSTD, 200, 64), rowFile("gpupartsslots4", COMPRESSION_ZSTD, 100, 64)};
        const std::vector<Case> cases{
            {"LZW, 128 MiB", COMPRESSION_LZW, 128, 64, 1, 200, 80, 3},
            {"zstd, 128 MiB", COMPRESSION_ZSTD, 128, 64, 1, 200, 80, 3},
            {"zstd, 128 MiB, 5 threads", COMPRESSION_ZSTD, 128, 64, 5, 200, 80, 1},
            {"LZW, 96 MiB in strips of 1 MiB", COMPRESSION_LZW, 96, 512, 1, 200, 80, 2},
            {"LZW, 260 MiB in strips of 1 MiB", COMPRESSION_LZW, 260, 512, 1, 200, 80, 2},
            {"zstd, 96 MiB in strips of 1 MiB", COMPRESSION_ZSTD, 96, 512, 1, 200, 80, 1},
            {"zstd, 260 MiB in strips of 1 MiB", COMPRESSION_ZSTD, 260, 512, 1, 200, 80, 2},
            {"LZW, 128 MiB, slots of 160 and 40 MiB", COMPRESSION_LZW, 128, 64, 1, 160, 40, 3},
            {"stored, 200 MiB, slots of 70 and 30 MiB", COMPRESSION_NONE, 200, 64, 1, 70, 30, 5},
            {"LZW, 128 MiB, slots of 190 and 10 MiB", COMPRESSION_LZW, 128, 64, 1, 190, 10, 1},
            {"zstd, 128 MiB, slots of 160 and 40 MiB, nvCOMP's memory for 70 and 30", COMPRESSION_ZSTD, 128, 64, 1, 70, 30, 3, 160}};
        const Rows lzw = rowFile("gpupartsslots5", COMPRESSION_LZW, 200, 64);
        std::string seen;
        // (a machine with fewer CPUs too)
        hooks("halfcpus:5");
        for(const Case &k : cases){
            const Rows f = rowFile("gpupartsslots3", k.codec, k.z, k.rows);
            const Rows &held = shape[k.first + k.second == 280 ? 0 : k.first + k.second == 200 ? 1 : 2];
            auto parted = [&](const uint64_t first){ setenv("CPPTIFF_GPU_PART_MAX_MB", std::to_string(first + 1).c_str(), 1); };
            // (so that as they end no more is free than the program leaves: that is the figure the next read plans by. So each goes twice, first for what it takes)
            parted(k.first);
            const uint64_t takes = memoryOnly([&]{ return once({&held}, out, 6000, 1); }).kept;
            Went two;
            if(k.then){
                parted(k.then);
                const uint64_t more = memoryOnly([&]{ return once({&lzw}, out, 0, 1, nullptr, false, -1, true); }).kept;
                parted(k.first);
                memoryOnly([&]{ return once({&held}, out, 6000, 1); });
                parted(k.then);
                // (with less it would go one part at a time, and keep no buffers. 600 MiB cut the parts to 75)
                setFree(more + 600*MiB);
                two = memoryOnly([&]{ return once({&lzw}, out, 0, 1, nullptr, false, -1, true); });
            }
            else two = memoryOnly([&]{ return once({&held}, out, (takes >> 20) + 40, 1); });
            unsetenv("CPPTIFF_GPU_PART_MAX_MB");
            setFree(40*MiB);
            frees();
            const Went w = once({&f}, out, 40, k.threads, nullptr, false, -1, true);
            const long gone = frees();
            seen += (seen.empty() ? " " : "; ") + std::string(k.what) + ": " + how(w);
            if(two.parts != 2 || w.parts != k.parts || w.one || w.two || w.cpu || w.made || gone || w.asked > 1 || w.held != two.held)
                wrong += " " + std::string(k.what) + ": " + how(two) + ", then " + how(w) + ", " + std::to_string(w.made) + " made, " + std::to_string(gone) + " freed, " + std::to_string(w.asked) + " questions;";
            unlink(f.path.c_str());
        }
        hooks("");
        shown("P37 the buffers of two parts held and 40 MiB free, parts", seen, true);
        for(const Rows &f : shape) unlink(f.path.c_str());
        unlink(lzw.path.c_str());
        release(out);
    }
    if(mine(Part0)){
        const auto frees = (long(*)())fn("fake_frees");
        const auto noLaunch = (void(*)(long))fn("fake_nolaunch");
        const Rows big = rowFile("gpupartstemp1", COMPRESSION_ZSTD, 200, 64), flat = rowFile("gpupartstemp2", COMPRESSION_NONE, 160, 64), lzw = rowFile("gpupartstemp3", COMPRESSION_LZW, 128, 64);
        Ptr out = 0;
        output(out, 200*MiB);
        setFree(ease);
        gpuReleaseTiffBuffers();
        std::string seen;
        // (the zstd stack in one part, with 220 MiB free after it, by which the next read plans: one stored as it is, in three parts, which gives the second slot its staging. The
        // reads after it plan by the 120 MiB or so that this leaves)
        const uint64_t takes = memoryOnly([&]{ return once({&big}, out, 6000, 1); }).kept;
        auto hold = [&]{
            const Went one = memoryOnly([&]{ return once({&big}, out, (takes >> 20) + 220, 1); }), last = memoryOnly([&]{ return once({&flat}, out, 0, 1, nullptr, false, -1, true); });
            if(one.parts != 1 || last.parts != 3 || !last.made || last.held <= one.held + 64*MiB || last.held > one.held + 100*MiB)
                wrong += " held by " + how(one) + " and " + how(last) + ", " + std::to_string(one.held >> 20) + " and " + std::to_string(last.held >> 20) + " MiB;";
            return last;
        };
        // (each read but the first of hold makes and frees nothing)
        auto later = [&](const Rows &f, const int parts, const uint64_t held, GpuTiffScratch* s = nullptr){
            frees();
            const Went w = once({&f}, out, 40, 1, s, false, -1, true);
            const long gone = frees();
            seen += " " + how(w);
            if(w.parts != parts || w.one || w.two || w.cpu || w.made || gone || w.asked > 1 || w.held != held)
                wrong += " " + how(w) + " in place of " + std::to_string(parts) + ", " + std::to_string(w.made) + " made, " + std::to_string(gone) + " freed, " + std::to_string(w.asked) + " questions, " + std::to_string(w.held >> 20) + " MiB held of " + std::to_string(held >> 20) + ";";
        };
        const uint64_t held = hold().held;
        for(const Rows* q : {&lzw, &big, &lzw, &big}) later(*q, q == &lzw ? 3 : 1, held);
        shown("P38 LZW, 128 MiB, and zstd, 200 MiB, with one slot's buffers for the zstd stack held and the other's staging alone, parts", seen, true);
        // (one whose caller has a scratch and no block for it, which gives back what it made: that is nothing)
        seen.clear();
        GpuTiffScratch noBlock;
        later(lzw, 3, held, &noBlock);
        later(big, 1, held);
        shown("P38 the LZW read with a scratch that has no block, then the zstd stack, parts", seen, !noBlock.used);
        // (72 MiB, in one part, as in parts of 64 and 8 next to nothing would run beside the first)
        seen.clear();
        const Rows uneven = rowFile("gpupartstemp8", COMPRESSION_LZW, 72, 64);
        later(uneven, 1, held);
        shown("P38 LZW, 72 MiB, whose second part would be small, parts", seen, true);
        // (strips that the CPU decodes, or that are stored as they are, beside the LZW ones: the same way. With zstd strips on the GPU nvCOMP's memory is theirs: not so)
        seen.clear();
        const Rows pack = rowFile("gpupartstemp4", COMPRESSION_PACKBITS, 40, 64), plain = rowFile("gpupartstemp5", COMPRESSION_NONE, 40, 64), some = rowFile("gpupartstemp6", COMPRESSION_ZSTD, 40, 64);
        for(const Rows* q : {&pack, &plain, &some}){
            frees();
            const Went w = once({&lzw, q}, out, 40, 1, nullptr, false, -1, true);
            const long gone = frees();
            seen += " " + how(w);
            if((q == &some ? w.parts != 1 : w.parts < 3) || w.made || gone || w.held != held) wrong += " " + std::to_string(w.made) + " made, " + std::to_string(gone) + " freed;";
        }
        later(big, 1, held);
        shown("P38 with 40 MiB of PackBits, stored as they are and of zstd in the same call, and the zstd stack again, parts", seen, true);
        // (another call while the read is at work, and one that lets go of all that is held: the read's buffers stay, and it is right. held: until its thread is at its first wait)
        seen.clear();
        const auto holdOn = (void(*)(int))fn("fake_hold");
        const auto isHeld = (int(*)())fn("fake_held");
        const Rows small = rowFile("gpupartstemp7", COMPRESSION_LZW, 4, 64);
        Ptr out2 = 0;
        output(out2, 4*MiB);
        std::memset((void*)out, 1, 128*MiB);
        frees(); freedInUse(); strays();
        bool good[2] = {false, false};
        std::thread t([&]{
            setCtx(ctx);
            std::string e1;
            holdOn(1);
            good[0] = !askedRead({GpuTiffRead{lzw.path, {}, (void*)(uintptr_t)out}}, false, nullptr, 1, e1);
        });
        for(int i = 0; i < 20000 && !isHeld(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool during = isHeld();
        gpuReleaseTiffBuffers();
        std::string e2;
        good[1] = !askedRead({GpuTiffRead{small.path, {}, (void*)(uintptr_t)out2}}, false, nullptr, 1, e2);
        gpuReleaseTiffBuffers();
        const uint64_t while_ = used();
        holdOn(0);
        t.join();
        good[0] = good[0] && !std::memcmp((void*)out, lzw.v.data(), lzw.v.size()*2);
        good[1] = good[1] && !std::memcmp((void*)out2, small.v.data(), small.v.size()*2);
        const long wrongFrees = freedInUse() + strays();
        seen += std::string(during ? " under way" : " over already") + ", " + std::to_string(while_ >> 20) + " MiB held then of " + std::to_string(held >> 20) + "; " + (good[0] ? "right" : "WRONG") + " and " + (good[1] ? "right" : "WRONG") + ", " + std::to_string(wrongFrees) + " buffers freed in use or twice";
        shown("P38 another read and gpuReleaseTiffBuffers while the LZW read is at work", seen, during && good[0] && good[1] && while_ >= held && !wrongFrees);
        gpuReleaseTiffBuffers();
        release(out2);
        // (a launch of the kernels that finds no memory, and all after it: the read is right by the CPU's way, and gives back what it held)
        seen.clear();
        hold();
        refuse(0, 1 << 30);
        noLaunch(1);
        const Went byCpu = once({&lzw}, out, 40, 1, nullptr, false, -1, true);
        refuse(0, 0);
        noLaunch(-1);
        setFree(ease);
        const Went after = once({&big}, out, 0, 1, nullptr, false, -1, true);
        const long wrongAfter = freedInUse() + strays();
        shown("P38 no memory for the kernels in the middle of the LZW read, then the zstd stack, parts", " " + how(byCpu) + ", then " + how(after) + ", " + std::to_string(wrongAfter) + " buffers freed in use or twice", after.parts == 1 && !wrongAfter);
        // (the second slot alone set aside, as where its end cannot be told, then the first alone, and then a read whose work does not end, an error: nothing is freed while that goes
        // on, whoever asks. Then the reads after it are right, each buffer is some slot's, and all of them can be let go of, each once. The second slot keeps the temporary memory that
        // it has for its strips, so that the zstd stack makes its own again; the first takes it along, and the stack leaves no more held than before)
        const auto hang = (void(*)(int))fn("fake_hang");
        for(const int aside : {1, 0, -1}){
            const bool stops = aside < 0;
            seen.clear();
            gpuReleaseTiffBuffers();
            const uint64_t none = used(), had = hold().held;
            frees(); freedInUse(); strays();
            if(stops){ setenv("CPPTIFF_GPU_TIMEOUT", "1", 1); hang(1); }
            else hooks(("slotlost:" + std::to_string(aside)).c_str());
            const std::string before = wrong;
            const Went lost = once({&lzw}, out, 40, 1, nullptr, false, -1, true);
            wrong = before;
            hooks("");
            if(stops) gpuReleaseTiffBuffers();
            const long gone = frees();
            const uint64_t still = used();
            hang(0);
            unsetenv("CPPTIFF_GPU_TIMEOUT");
            setFree(ease);
            const Went next = once({&big}, out, 0, 1, nullptr, false, -1, true), again = once({&lzw}, out, 0, 1, nullptr, false, -1, true), big2 = once({&big}, out, 0, 1, nullptr, false, -1, true);
            gpuReleaseTiffBuffers();
            const long bad = freedInUse() + strays();
            const uint64_t left = used();
            seen = std::string(lost.ok ? " no error, parts " + how(lost) : " an error") + ", " + std::to_string(gone) + " buffers freed, " + std::to_string(still >> 20) + " MiB held of " + std::to_string(had >> 20) + "; then parts " + how(next) + ", " + std::to_string(next.made) + " made, " + std::to_string(next.held >> 20) + " MiB held, " + how(again) + ", " + how(big2) + "; " +
                   std::to_string(left >> 20) + " MiB once all is let go of of " + std::to_string(none >> 20) + "; " + std::to_string(bad) + " buffers freed in use or twice";
            shown(stops ? "P38 the LZW read's work does not end" : aside ? "P38 the LZW read's second slot set aside" : "P38 the LZW read's first slot set aside", seen,
                  lost.ok != stops && lost.parts == (stops ? 0 : 3) && !gone && still == had && left == none && !bad && (aside != 1 || next.made > 0) && (aside != 0 || next.held <= had));
        }
        // (P39: a zstd stack in two parts, a slot each, with 100 MiB free after it. Then strips of 4 MiB, the second of each slice with a quarter of its rows)
        wrong.clear();
        seen.clear();
        const Rows two = rowFile("gpupartstemp9", COMPRESSION_ZSTD, 128, 64), tails = rowFile("gpupartstemp10", COMPRESSION_ADOBE_DEFLATE, 120, 2048, 0, 5), less = rowFile("gpupartstemp11", COMPRESSION_ADOBE_DEFLATE, 60, 2048, 0, 5);
        const char* const nv = std::getenv("CPPTIFF_NVCOMP_LIBRARY");
        void* const nvcomp = nv ? dlopen(nv, RTLD_NOW) : nullptr;
        const auto names = nvcomp ? (void(*)(size_t))dlsym(nvcomp, "fake_deflatenames") : nullptr;
        if(names) names(MiB);
        else wrong += " no fake_deflatenames;";
        // (nvCOMP's first deflate read asks the driver for more)
        once({&tails}, out, 6000, 1);
        setenv("CPPTIFF_GPU_PART_MAX_MB", "65", 1);
        const uint64_t takes2 = memoryOnly([&]{ return once({&two}, out, 6000, 1); }).kept;
        const Went both = memoryOnly([&]{ return once({&two}, out, (takes2 >> 20) + 100, 1); });
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        const uint64_t held2 = both.held;
        // (in the same two parts, for which each slot's temporary memory has to be where it was)
        auto twoAgain = [&](){
            setenv("CPPTIFF_GPU_PART_MAX_MB", "65", 1);
            later(two, 2, held2);
            unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        };
        for(GpuTiffScratch* s : {(GpuTiffScratch*)nullptr, (GpuTiffScratch*)nullptr, &noBlock}){
            later(tails, 2, held2, s);
            twoAgain();
        }
        shown("P39 deflate, 120 MiB in strips of 4 MiB and short last ones, and zstd, 128 MiB, whose two parts' buffers are held, parts", seen, both.parts == 2);
        // (with as much temporary memory as the strips take, which is then more than their buffers: as before)
        seen.clear();
        if(names) names(0);
        later(tails, 4, held2);
        if(names) names(MiB);
        shown("P39 the same where nvCOMP asks for more than the decoded strips' buffers have, parts", seen, true);
        seen.clear();
        later(less, 2, held2);
        twoAgain();
        shown("P39 60 MiB of such strips, which the image's rows would leave in one part, and the zstd stack, parts", seen, true);
        // (one slot alone set aside, the other's buffers then change back, or work that does not end: the stack after it leaves no more held than before, and nothing is left once
        // all is let go of)
        for(const int aside : {1, 0, -1}){
            const bool stops = aside < 0;
            seen.clear();
            gpuReleaseTiffBuffers();
            const uint64_t none = used();
            setenv("CPPTIFF_GPU_PART_MAX_MB", "65", 1);
            const uint64_t had = memoryOnly([&]{ return once({&two}, out, (takes2 >> 20) + 100, 1); }).held;
            unsetenv("CPPTIFF_GPU_PART_MAX_MB");
            frees(); freedInUse(); strays();
            if(stops){ setenv("CPPTIFF_GPU_TIMEOUT", "1", 1); hang(1); }
            else hooks(("slotlost:" + std::to_string(aside)).c_str());
            const std::string before = wrong;
            const Went lost = once({&tails}, out, 40, 1, nullptr, false, -1, true);
            wrong = before;
            hooks("");
            if(stops) gpuReleaseTiffBuffers();
            const long gone = frees();
            const uint64_t still = used();
            hang(0);
            unsetenv("CPPTIFF_GPU_TIMEOUT");
            setFree(ease);
            setenv("CPPTIFF_GPU_PART_MAX_MB", "65", 1);
            const Went next = once({&two}, out, 0, 1, nullptr, false, -1, true);
            unsetenv("CPPTIFF_GPU_PART_MAX_MB");
            const Went again = once({&tails}, out, 0, 1, nullptr, false, -1, true);
            gpuReleaseTiffBuffers();
            const long bad = freedInUse() + strays();
            const uint64_t left = used();
            seen = std::string(lost.ok ? " no error, parts " + how(lost) : " an error") + ", " + std::to_string(gone) + " buffers freed, " + std::to_string(still >> 20) + " MiB held of " + std::to_string(had >> 20) + "; then parts " + how(next) + ", " + std::to_string(next.made) + " made, " + std::to_string(next.held >> 20) + " MiB held, " + how(again) + "; " +
                   std::to_string(left >> 20) + " MiB once all is let go of of " + std::to_string(none >> 20) + "; " + std::to_string(bad) + " buffers freed in use or twice";
            shown(stops ? "P39 the deflate read's work does not end" : aside ? "P39 the deflate read's second slot set aside" : "P39 the deflate read's first slot set aside", seen,
                  lost.ok != stops && lost.parts == (stops ? 0 : 2) && !gone && still == had && next.held <= had && left == none && !bad);
        }
        if(names) names(0);
        for(const Rows* q : {&big, &flat, &lzw, &pack, &plain, &some, &small, &uneven, &two, &tails, &less}) unlink(q->path.c_str());
        release(out);
    }
    // (P36)
    if(mine(Part1)){
        const Rows was = rowFile("gpupartswas", COMPRESSION_LZW, 4, 64), larger = rowFile("gpupartslarger", COMPRESSION_LZW, 6, 64),
                   smaller = rowFile("gpupartssmaller", COMPRESSION_NONE, 2, 64), other = rowFile("gpupartsother", COMPRESSION_LZW, 2, 64);
        const std::string named = dir + "/gpupartsnamed.tif";
        Ptr out = 0;
        output(out, 16*MiB);
        const auto bytes = [](const Rows &f){ return (uint64_t)f.v.size()*2; };
        std::string wrong;
        for(const bool flip : {false, true}) for(const bool batch : {false, true}) for(const bool told : {true, false}) for(const Rows* now : {&was, &larger, &smaller}){
            // (out was made for was; the name is now's file by the time the library looks)
            unlink(named.c_str());
            if(symlink(now->path.c_str(), named.c_str())) wrong += " no link";
            std::memset((void*)(uintptr_t)out, 0x5A, 16*MiB);
            std::vector<GpuTiffRead> reads{GpuTiffRead{named, {}, (void*)(uintptr_t)out}};
            std::vector<uint64_t> sizes{bytes(was)};
            if(batch){ reads.insert(reads.begin(), GpuTiffRead{other.path, {}, (void*)(uintptr_t)(out + 8*MiB)}); sizes.insert(sizes.begin(), bytes(other)); }
            // (not told: no list, or in a batch one that ends before the read)
            if(!told) sizes.pop_back();
            std::string e;
            const bool ok = !askedRead(reads, flip, nullptr, 2, e, nullptr, sizes.empty() ? nullptr : &sizes), fits = !told || now == &was;
            const uint8_t* const o = (const uint8_t*)(uintptr_t)out;
            const bool untouched = std::all_of(o, o + 16*MiB, [](const uint8_t b){ return b == 0x5A; });
            const bool right = fits ? ok && (flip || !std::memcmp(o, now->v.data(), bytes(*now))) : !ok && untouched && e.find("was changed while it was read") != std::string::npos;
            if(!right) wrong += std::string(flip ? " F" : " C") + (batch ? ", batch" : "") + (told ? ", size given" : "") + (now == &was ? ", same" : now == &larger ? ", larger" : ", smaller") + (ok ? " read;" : ": " + e.substr(0, 120) + ";");
        }
        check(wrong.empty(), "P36 a file exchanged after out was made for it" + wrong);
        for(const std::string &p : {was.path, larger.path, smaller.path, other.path, named}) unlink(p.c_str());
    }
    // (also in the groups after the last that asked, whichever this entry has)
    early += freedInUse();
    check(!early, "P8 no buffer let go in any read before the copies to it ended (" + std::to_string(early) + ")");
    if(mine(Part4)) check(toldShort > 0, "reads were told that they are short of memory: " + std::to_string(toldShort.load()));
    std::printf("%d of %d GPU parts checks passed\n", total_ - failures, total_);
    return failures ? 1 : 0;
}
