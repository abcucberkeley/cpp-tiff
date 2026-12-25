// GPU reads short of GPU memory by the size that nvCOMP names, planned by what their zstd strips are counted to take (tempAsk and zstdNeedPerByte in
// gpureadtiff.cpp), without a GPU: tests/fakecuda.cpp stands in for the driver and tests/fakenvcomp6.cpp for an nvCOMP whose need zstdwork.h counts.
// Usage: gpuCountTest <folder>; needs the environment that CMakeLists.txt gives its test. Nothing here says how fast a read is. Every read is checked
// for its values, and every call of nvCOMP for zstd strips for the memory it was given: at least what its own strips take, and 64 bytes
//   C1 a stack of 64 and one of 128 MiB with room by the count and none by the named size: two parts under way, in buffers each made once, no more of
//      the GPU's memory than told, nothing refused, one call of nvCOMP a part, none kept. Less memory: parts by the count, two and then one at a time, then the CPU, with
//      nothing in between and no buffer refused where two go
//   C2 the estimate a third of what it is: more calls a part, and not one call of the driver more
//   C3 stacks whose dear strips the look does not see, or sees some of: right, five calls a part at most, two where it sees some
//   C4 what is not planned by the count: another build of nvCOMP, a cold file, deflate beside zstd, parts of a size that was set, the read that starts nvCOMP,
//      strips stored almost as they are, a frame whose need is not known. The driver is called as often as with the build that is not known
//   C5 the room between the strips and the end mark, up to 4 MiB: a byte changed at its end is not told, nor one right before the mark at the buffer's end; one in the mark is an error
//   C6 4 and 8 threads read at once
//   C7 with CPPTIFF_GPU_STRICT=1 a read that works with so much free memory works with more, zstd, deflate and LZW; and two threads at once
//   C8 a caller that asks to be told: not of a read that has room by the count; else told by the named size, as with the other build, and read in the block
//   C9 small parts whose pinned buffer is refused, and parts short of memory: cut all the same
//   C10 a batch of ten files
//   C13 slices whose short last strip is stored with all the rows of the others, looked at and counted as such
//   C14 slices of a strip of 1 MiB and one of a row, which has the room of a whole one: counted with plenty of memory too, each kind of strip by itself, where nvCOMP
//      names 256 MiB more for that room; ten reads of it make their buffers once. Stored with all the rows the count is of those. Not of a cold file, nor with less.
//      Images so small that the small frames of the library's own do not fit beside their strips: these go in more calls, each given what is counted for its own
//   C11 the room between the strips and the end mark whole at every amount of free memory in steps of 64 KiB, or no strip decoded by nvCOMP
//   C15 the room in front of the decoded strips: never less than the library's frontGap for a call of nvCOMP for zstd strips, here in every read of this test;
//      in lent memory with the strips as stored, which lie there. None where all are deflate. It is in what a read counts as its need: with room by the count
//      the buffers of stacks 64 KiB apart take what was counted, a block of the bytes told as needed holds the read in the parts told of, and one of the
//      least told a part in all
//   C16 the strips whose sequences are followed, those that could leave the buffer, and the room that a strip's check is told of, behind and in front: that of the buffer it goes to, in a new one, one kept that is bigger and one of the bytes asked;
//      in lent memory up to the part's own other buffers; and where strips are read before the buffers are made what the part has for sure, no more than it gets
//   C17 a read with no room for its smallest part: by the CPU, with no parts planned for the GPU first
//   C18 threads with small stacks, in a program linked to the library: the smallest starts, one of 64 KiB more reads
//   C19 following a zstd frame's sequences: as zstd's own decoder says, sound or with a byte changed
//   C12 what a read does that goes by the CPU with the build that is not known: the same, with as many calls of the driver, but where only the count finds room for a part; and one that goes by the GPU there does so
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <climits>
#include <dlfcn.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include "zstdagree.h"
#include "gpureadtiff.h"
#include "gpu/gpucommon.h"
#define ZSTDCHECK_NAMESPACE gpucount_zstdcheck
#include "gpu/zstdcheck.h"
#include "tiffio.h"
typedef unsigned long long Ptr;
static int total = 0, failures = 0;
static void check(const bool ok, const std::string &what){
    total++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}
static const uint64_t MiB = 1 << 20, X = 1024, Y = 512, ease = 6144*MiB;    // (slices of 1 MiB)
// (the strips' contents: stored in half of the bytes and dear to decode; cheap; as a camera's at zstd's level 1; stored as they are; noise that comes again after 5/8 of the strip)
enum Kind { Dense, Light, Camera, Noise, Again };
struct File { std::string path; std::vector<uint16_t> v; uint64_t rows; };
template <class F> static File make(const std::string &path, const int codec, const uint64_t z, const uint64_t rows, F kindOf, const size_t flushed = 0, const bool all = false, const uint64_t Y = ::Y){
    File f{path, std::vector<uint16_t>(X*Y*z), Y};
    std::mt19937 r(7);
    TIFF* const t = TIFFOpen(path.c_str(), "w");
    bool ok = t != nullptr;
    for(uint64_t s = 0; ok && s < z; s++){
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
        TIFFSetField(t, TIFFTAG_COMPRESSION, codec); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)rows);
        for(uint64_t q = 0; q < Y/rows; q++){
            const Kind kind = kindOf(s*(Y/rows) + q);
            uint16_t* const p = f.v.data() + (s*Y + q*rows)*X;
            for(uint64_t i = 0; i < rows*X; i++)
                p[i] = (uint16_t)(kind == Dense ? 100 + (r() & 31) : kind == Light ? (i/7)%3000 + s : kind == Camera ? ((r() & 7) ? i%50 + s : r() & 255) : kind == Again && i >= rows*X/8*5 ? p[i - rows*X/8*5] : r());
            if(codec == COMPRESSION_ZSTD) TIFFSetField(t, TIFFTAG_ZSTD_LEVEL, kind == Dense || kind == Again ? 3 : 1);
            // (flushed: one strip, the first that a read looks at, or all, as frames in which zstd ends a block after every so many bytes: such blocks take more memory each)
            if(flushed && (all || s*(Y/rows) + q == z*(Y/rows)/32)){
                std::vector<char> b(rows*X*2*4);
                ZSTD_CCtx* const c = ZSTD_createCCtx();
                ZSTD_CCtx_setPledgedSrcSize(c, rows*X*2);
                ZSTD_outBuffer o{b.data(), b.size(), 0};
                for(size_t at = 0; at < rows*X*2; at += flushed){ ZSTD_inBuffer in{(const char*)p + at, flushed, 0}; ZSTD_compressStream2(c, &o, &in, at + flushed < rows*X*2 ? ZSTD_e_flush : ZSTD_e_end); }
                ZSTD_freeCCtx(c);
                ok = TIFFWriteRawStrip(t, (uint32_t)q, b.data(), (tmsize_t)o.pos) >= 0 && ok;
            }
            else ok = TIFFWriteEncodedStrip(t, (uint32_t)q, p, (tmsize_t)(rows*X*2)) >= 0 && ok;
        }
        ok = TIFFWriteDirectory(t) && ok;
    }
    if(t) TIFFClose(t);
    if(!ok){ std::printf("FAIL no file\n"); std::exit(1); }
    return f;
}
// How far each strip's zstd frame could reach by its headers, on and back, worked out here from the file (a sound one) and from the tables as they are built for a
// decoder, not from what the library's check makes of their descriptions: a sequence takes its tables' longest lengths, and goes back by the farthest offset of the
// highest code; with the predefined offsets' table, of the highest code that its sequences use
// (predefined: how many blocks have that table; uneven: how many of these come out even too with a sequence more or less than they have, or without their last byte read)
struct Reaches { size_t on, back; };
static std::vector<Reaches> reaches(const File &f, size_t &predefined, size_t &uneven){
    using namespace gpucount_zstdcheck;
    std::vector<Reaches> out;
    TIFF* const t = TIFFOpen(f.path.c_str(), "r");
    if(!t) return out;
    do for(uint32_t q = 0; q < TIFFNumberOfStrips(t); q++){
        std::vector<uint8_t> z((size_t)TIFFRawStripSize(t, q));
        if(TIFFReadRawStrip(t, q, z.data(), (tmsize_t)z.size()) != (tmsize_t)z.size()) break;
        const size_t size = (size_t)ZSTD_getFrameContentSize(z.data(), z.size()), room = size > ((size_t)1 << 40) ? (size_t)TIFFStripSize(t) : size;
        const int single = z[4] >> 5 & 1;
        size_t at = 5 + !single + (z[4] >> 6 ? (size_t)1 << (z[4] >> 6) : (size_t)single), on = 0, back = 8;
        SeqTables tables;
        for(bool last = false; !last; ){
            const uint32_t h = z[at] | z[at+1] << 8 | (uint32_t)z[at+2] << 16;
            const size_t bytes = h >> 3;
            const uint8_t* p = z.data() + at + 3;
            const uint8_t* const end = p + bytes;
            last = h & 1;
            at += 3 + ((h >> 1 & 3) == 1 ? 1 : bytes);
            if((h >> 1 & 3) != 2){ on += bytes; continue; }
            const int kind = p[0] & 3, format = p[0] >> 2 & 3, head = kind < 2 ? (format == 1 ? 2 : format == 3 ? 3 : 1) : format < 2 ? 3 : format + 2;
            uint64_t v = 0;
            for(int i = 0; i < head; i++) v |= (uint64_t)p[i] << (8*i);
            const int bits = format < 2 ? 10 : format == 2 ? 14 : 18;
            const size_t literals = kind < 2 ? (size_t)(v >> (head == 1 ? 3 : 4)) : (size_t)(v >> 4 & ((1u << bits) - 1));
            p += head + (kind == 0 ? literals : kind == 1 ? 1 : (size_t)(v >> (4 + bits) & ((1u << bits) - 1)));
            size_t n = *p++;
            if(n == 255){ n = p[0] + ((size_t)p[1] << 8) + 0x7f00; p += 2; }
            else if(n > 127) n = ((n - 128) << 8) + *p++;
            if(!n){ on += literals; continue; }
            const int modes = *p++;
            SeqTable* const three[3] = {&tables.literals, &tables.offsets, &tables.matches};
            for(int k = 0; k < 3; k++){
                const int mode = modes >> (6 - 2*k) & 3;
                if(mode == 3) continue;
                three[k]->set(mode == 0 ? SeqTable::Predefined : mode == 1 ? SeqTable::OneCode : SeqTable::Described, p, (uint64_t)(end - p));
                uint64_t used = mode == 1;
                cellsOf(*three[k], (SeqKind)k, &used);
                p += used;
            }
            uint64_t codes = 0;
            if(tables.offsets.kind == SeqTable::Predefined){
                auto walk = [&](const uint8_t* const from, const uint64_t count, uint64_t &seen){ return walkSequences<Walk::Offsets>(from, (uint64_t)(end - from), count, tables.literals, tables.offsets, tables.matches, room, seen, nullptr); };
                uint64_t other = 0;
                predefined++;
                uneven += !walk(p, n, codes) + walk(p, n + 1, other) + walk(p, n - 1, other) + walk(p + 1, n, other);
            }
            int code = tables.offsets.highest;
            while(codes && !(codes >> code & 1)) code--;
            // (offset code 1, and a literal length of 0: the last offset less 1, a byte more for each sequence)
            bool one = codes >> 1 & 1, none = false;
            const uint64_t* const lits = cellsOf(tables.literals, Literals);
            const uint64_t* const offs = cellsOf(tables.offsets, Offsets);
            for(int i = 0; i < 1 << tables.literals.log; i++) none = none || !(uint32_t)lits[i];
            if(!codes) for(int i = 0; i < 1 << tables.offsets.log; i++) one = one || (uint32_t)offs[i] == 2;
            if(one && none) on += n;
            on += std::max(literals, n*codeTo(Literals, (uint32_t)tables.literals.highest)) + n*codeTo(Matches, (uint32_t)tables.matches.highest);
            if(code > 1) back = std::max(back, ((size_t)2 << code) - 4);
        }
        out.push_back({on, back});
    } while(TIFFReadDirectory(t));
    TIFFClose(t);
    return out;
}
int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 3;      // (C6's)
    void* const lib = dlopen("libcuda.so.1", RTLD_NOW);
    void* const nv = dlopen(std::getenv("CPPTIFF_NVCOMP_LIBRARY"), RTLD_NOW);
    auto fn = [&](void* l, const char* n){ void* const p = l ? dlsym(l, n) : nullptr; if(!p){ std::printf("FAIL no stand-in's %s\n", n); std::exit(1); } return p; };
    const auto setFree = (void(*)(uint64_t))fn(lib, "fake_free");
    const auto used = (uint64_t(*)())fn(lib, "fake_used"), peak = (uint64_t(*)())fn(lib, "fake_peak");
    const auto refused = (long(*)())fn(lib, "fake_refused"), allocs = (long(*)())fn(lib, "fake_allocs"), calls = (long(*)())fn(lib, "fake_drivercalls"), queries = (long(*)())fn(lib, "fake_queries");
    const auto pinnedMost = (void(*)(uint64_t))fn(lib, "fake_pinned");
    const auto late = (void(*)(int))fn(lib, "fake_late");
    const auto strays = (long(*)())fn(lib, "fake_strays");
    const auto reset = (void(*)())fn(lib, "fake_reset");
    const auto take = (int(*)(Ptr*, size_t))fn(lib, "cuMemAlloc_v2");
    const auto release = (int(*)(Ptr))fn(lib, "cuMemFree_v2");
    const auto retain = (int(*)(void**, int))fn(lib, "cuDevicePrimaryCtxRetain");
    const auto setCtx = (int(*)(void*))fn(lib, "cuCtxSetCurrent");
    const auto clearBatches = (void(*)(int))fn(nv, "fake_batchesclear");
    const auto batchAt = (int(*)(size_t, size_t*, size_t*, uint64_t*))fn(nv, "fake_batch");
    const auto batchRoom = (int(*)(size_t, size_t*, size_t*))fn(nv, "fake_batchroom");
    const auto batchSmall = (size_t(*)(size_t))fn(nv, "fake_batchsmall");
    const auto refuse = (void(*)(long, long))fn(lib, "fake_refuse");
    const auto countAll = (void(*)())fn(nv, "fake_countall");
    const auto countedCalls = (long(*)(long*))fn(nv, "fake_countedcalls");
    const auto leastRoom = (size_t(*)())fn(nv, "fake_leastroom");
    const auto placeAt = (int(*)(size_t, size_t*, size_t*))fn(nv, "fake_place");
    const auto leastFront = (size_t(*)())fn(nv, "fake_leastfront"), leastFrontOther = (size_t(*)())fn(nv, "fake_leastfrontother");
    const auto result = (void(*)(long, long, size_t, size_t, size_t, int, long))fn(nv, "fake_result");
    const auto resultBack = (void(*)(int))fn(nv, "fake_resultback");
    const auto outBuffer = (size_t(*)())fn(nv, "fake_outbuffer");
    std::string why, e;
    if(!gpuReadTiffAvailable(why)){ std::printf("FAIL the stand-in driver was not taken: %s\n", why.c_str()); return 1; }
    void* ctx = nullptr;
    retain(&ctx, 0);
    setCtx(ctx);
    late(1);
    countAll();
    auto hook = [&](const std::string &h){ setenv("CPPTIFF_GPU_TEST_FAIL", ("countcold:1" + (h.empty() ? "" : "," + h)).c_str(), 1); };
    auto noCpu = [&](const bool on){ setenv("CPPTIFF_GPU_TEST_NO_CPU", on ? "1" : "0", 1); };
    hook("");
    noCpu(true);
    auto output = [&](const size_t n){ Ptr p = 0; setFree(ease); if(take(&p, n)){ std::printf("FAIL no output\n"); std::exit(1); } return p; };
    // (what a read did. way: whole by the count, two or one part at a time, by the CPU, or with room by the named size; most: the most calls of nvCOMP for a part; few: batches given too little)
    struct Went {
        bool ok = false, isShort = false, counted = false, borrowed = false, line = false;
        unsigned long long wants = 0, count = 0, freeB = 0, parts = 0;
        std::string way, err;
        long refused = 0, made = 0, calls = 0;
        long strays = 0;       // (marks and strips that the read's kernels were given outside the memory that it holds)
        uint64_t peak = 0, kept = 0;
        int batches = 0, few = 0, most = 0, onCpu = 0;     // (onCpu: reads that the CPU took)
        size_t strips = 0;     // (the zstd strips in all calls)
        bool lastAlone = false;     // (whether a call held one small frame alone)
        size_t small = 0;      // (the small frames of the library's own in all calls, see fillFrame in gpureadtiff.cpp)
        size_t behind = 0;     // (the least room between a call's strips and the end mark, ~0: none)
        size_t front = 0;      // (the least room in front of a call's zstd strips, ~0: none)
        std::vector<size_t> followed;   // (the zstd strips whose sequences were followed: the bytes in front of each)
        bool heldToStart = true;        // (each of them held to its own first byte, not told of those)
        bool noRoom = false;
        struct Gap { size_t behind, front, decoded, on, back; bool looked; };     // (on, back: how far the strip's headers let it reach)
        std::vector<Gap> told, has;     // (each zstd strip's room as its check was told of it, see C16, and in the memory it went to; by place)
        std::string rooms;     // (each call's strips and the room between them and the end mark, in KiB; "LESS" where it is less than the rule says, see roomLeast)
    };
    // (the room between the strips and the end mark of a part planned by the count, by the rule: what the count saves of the size nvCOMP names, 3.05 times the strips here, up to
    // 4 MiB. The plan is of the estimate: a tenth more than the dearest strips looked at take, for strips all alike less than 1.25 times their count; no
    // less than a quarter of the named size or than nvCOMP names for one strip; and 64 bytes, up to 4 KiB)
    auto roomLeast = [](const size_t total, const uint64_t need, const size_t n) -> size_t {
        const double named = 3.05*(double)total, planned = std::max({1.25*(double)need, named/4, named/(double)n}) + 4096 + 64;
        return named < planned + 4096 ? 0 : (size_t)std::min(4.0*(double)MiB, named - planned - 4096);
    };
    // (stay: a read after another, with what that one left)
    bool stay = false;
    auto read = [&](const std::vector<const File*> &files, const Ptr out, const double mb, const int threads, GpuTiffScratch* s = nullptr, const bool flip = false){
        Went w;
        if(!stay){
            setFree(ease);
            gpuReleaseTiffBuffers();
        }
        std::vector<GpuTiffRead> reads;
        uint64_t at = 0;
        for(const File* f : files){ reads.push_back(GpuTiffRead{f->path, {}, (void*)(uintptr_t)(out + at)}); at += f->v.size()*2; }
        std::memset((void*)out, 1, at);
        if(!stay) setFree((uint64_t)(mb*(double)MiB));
        const uint64_t before = used();
        refused(); allocs(); calls(); queries(); strays();
        clearBatches(1);
        leastRoom(); leastFront();
        const std::string log = dir + "/line.txt";
        std::fflush(stderr);
        const int was = dup(2), to = open(log.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        dup2(to, 2);
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        w.ok = gpuReadTiff(reads, flip, nullptr, threads, w.err, s) == 0;
        unsetenv("CPPTIFF_GPU_PROFILE");
        std::fflush(stderr);
        dup2(was, 2);
        close(was);
        close(to);
        w.strays = strays(); w.refused = refused(); w.made = allocs(); w.calls = calls() + queries(); w.peak = peak() - std::min(before, peak()); w.kept = used() - std::min(used(), before);
        std::string text;
        if(FILE* q = std::fopen(log.c_str(), "r")){ char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, q))) text.append(b, n); std::fclose(q); }
        at = 0;
        if(const size_t l = text.find(" read on the CPU instead"); l != std::string::npos){ size_t b = l; while(b && std::isdigit((unsigned char)text[b-1])) b--; w.onCpu = std::atoi(text.c_str() + b); }
        // (MATLAB's order: a slice column by column)
        auto flipped = [&](const File &f){
            const uint16_t* const got = (const uint16_t*)(out + at);
            const uint64_t slices = f.v.size()/(X*f.rows);
            for(uint64_t z = 0; z < slices; z++) for(uint64_t y = 0; y < f.rows; y++) for(uint64_t x = 0; x < X; x++) if(got[(z*X + x)*f.rows + y] != f.v[(z*f.rows + y)*X + x]) return false;
            return true;
        };
        if(w.ok) for(const File* f : files){ w.ok = w.ok && flip ? flipped(*f) : w.ok && !std::memcmp((void*)(out + at), f->v.data(), f->v.size()*2); at += f->v.size()*2; if(!w.ok) w.err = "WRONG VALUES"; }
        const size_t l = text.find("cpptiff GPU memory: short: ");
        if(l != std::string::npos && text.find("cpptiff GPU memory: ", l + 9) == std::string::npos){
            const char* const q = text.c_str() + l + std::strlen("cpptiff GPU memory: short: ");
            char yes[4] = "", lent[4] = "";
            long long thread = 0;
            w.counted = std::sscanf(q, "%3[a-z] (wants %llu MiB, %llu counted, %llu MiB free), borrowed: %3[a-z], batches: %llu, thread %lld\n", yes, &w.wants, &w.count, &w.freeB, lent, &w.parts, &thread) == 7;
            w.line = w.counted || std::sscanf(q, "%3[a-z] (wants %llu MiB, %llu MiB free), borrowed: %3[a-z], batches: %llu, thread %lld\n", yes, &w.wants, &w.freeB, lent, &w.parts, &thread) == 6 ||
                     std::sscanf(q, "%3[a-z] (not asked), borrowed: %3[a-z], batches: %llu, thread %lld\n", yes, lent, &w.parts, &thread) == 4;
            w.isShort = !std::strcmp(yes, "yes");
            w.borrowed = !std::strcmp(lent, "yes");
        }
        auto has = [&](const char* q){ return text.find(q) != std::string::npos; };
        w.way = has("two parts at a time") ? "two" : has("one part at a time") ? "one" : has("strips decoded on the host and placed") ? "cpu" : has("room by the count") ? "whole" : "room";
        const size_t up = text.find("by the count, up to ");
        w.most = up == std::string::npos ? 1 : std::atoi(text.c_str() + up + 20);
        for(size_t l = 0; (l = text.find("cpptiff test hook gaps: ", l)) != std::string::npos; l++){
            Went::Gap g;
            char what[8] = "";
            if(std::sscanf(text.c_str() + l + 24, "%zu behind, %zu in front, %zu decoded, up to %zu on, %zu back, %7s", &g.behind, &g.front, &g.decoded, &g.on, &g.back, what) == 6){
                g.looked = !std::strcmp(what, "looked");
                w.told.push_back(g);
            }
            size_t before = 0, held = 1;
            if(std::sscanf(text.c_str() + l + 24, "followed, %zu in front, held to %zu", &before, &held) >= 1){ w.followed.push_back(before); w.heldToStart = w.heldToStart && !held; }
        }
        for(size_t i = 0, before = 0, after = 0; placeAt(i, &before, &after); i++) w.has.push_back({after, before, 0, 0, 0, false});
        for(auto* v : {&w.told, &w.has}) std::sort(v->begin(), v->end(), [](const Went::Gap &a, const Went::Gap &b){ return a.front < b.front; });
        size_t n = 0, temp = 0;
        uint64_t need = 0;
        for(; batchAt((size_t)w.batches, &n, &temp, &need); w.batches++) {
            w.few += temp < need + (w.counted ? 64 : 0);
            w.small += batchSmall((size_t)w.batches);
            w.strips += n;
            w.lastAlone = w.lastAlone || (!n && batchSmall((size_t)w.batches) == 1);
            size_t total = 0, room = 0;
            batchRoom((size_t)w.batches, &total, &room);
            w.rooms += " " + std::to_string(total >> 10) + ":" + std::to_string(room >> 10) + (room < roomLeast(total, need, n) ? "LESS" : "");
        }
        clearBatches(0);
        w.behind = leastRoom();
        w.front = leastFront();
        w.noRoom = (!s && w.behind < ctcuda::endGap + 16) || w.front < ctcuda::frontGap(0);     // (a block's end is not a part's)
        return w;
    };
    auto shown = [](const Went &w){
        return (w.strays ? " " + std::to_string(w.strays) + " OUTSIDE ITS MEMORY," : "") + " " + w.way + (w.isShort ? ", short" : "") + ", wants " + std::to_string(w.wants) + " MiB" + (w.counted ? ", " + std::to_string(w.count) + " counted" : "") + ", " + std::to_string(w.parts) + " parts in " +
               std::to_string(w.batches) + " calls, at most " + std::to_string(w.most) + ", " + std::to_string(w.made) + " buffers, " + std::to_string(w.refused) + " refused, " + std::to_string(w.few) + " given too little, " + (w.batches ? std::to_string(w.behind >> 10) + " KiB end room, " + std::to_string(w.front >> 10) + " KiB in front, " : "") +
               std::to_string(w.kept >> 20) + " MiB kept, " + std::to_string(w.calls) + " driver calls " + w.err.substr(0, 200);
    };
    auto fine = [](const Went &w){ return w.ok && w.line && !w.few && !w.noRoom && !w.strays; };
    Ptr out = output(256*MiB);
    const std::string p = dir + "/gpucount_";
    const File cam = make(p + "cam.tif", COMPRESSION_ZSTD, 64, 16, [](uint64_t){ return Camera; });
    // (nvCOMP started)
    {
        const Went w = read({&cam}, out, 6000, 1);
        check(fine(w) && !w.isShort && !w.counted && w.way == "room", "a read with room:" + shown(w));
    }
    // C1
    const File big = make(p + "big.tif", COMPRESSION_ZSTD, 128, 16, [](uint64_t){ return Camera; });
    for(const File* f : {&cam, &big}){
        const uint64_t size = f->v.size()*2 >> 20;
        const std::string name = "C1 " + std::to_string(size) + " MiB ";
        const Went w = read({f}, out, 3.4*(double)size, 1);
        check(fine(w) && w.isShort && w.counted && w.way == "whole" && w.batches == (int)w.parts && w.parts > 1 && w.made == 8 && !w.refused && !w.kept && w.count < w.wants && w.rooms.find("LESS") == std::string::npos && w.peak <= (w.count + 3)*MiB,
              name + "by the count:" + shown(w) + ", peak " + std::to_string(w.peak >> 20) + " MiB; strips and room of each call, KiB:" + w.rooms);
        // (cpu, one, two, whole, room: never back as more is free)
        const std::vector<std::string> order = {"cpu", "one", "two", "whole", "room"};
        std::string seen, wrong;
        size_t was = 0;
        for(uint64_t mb = 12; mb <= 6*size; mb += mb < 3*size ? 4 : 32){
            const Went g = read({f}, out, (double)mb, 1);
            const size_t now = std::find(order.begin(), order.end(), g.way) - order.begin();
            if(seen.empty() || now != was) seen += " " + std::to_string(mb) + " " + g.way;
            if(!fine(g) || now < was || (now > 1 && g.refused) || (g.isShort && g.kept) || (g.isShort && now && !g.counted) || g.most > 1) wrong += " " + std::to_string(mb) + ":" + shown(g);
            was = now;
        }
        check(wrong.empty() && was == 4, name + "from so many MiB free on:" + seen + (wrong.empty() ? "" : ". WRONG" + wrong.substr(0, 1500)));
    }
    // (after a read that left buffers with room for the strips and none for nvCOMP's memory, for which it was asked before the count: 60 MiB, one part with 512 MiB
    // free as with less, so that it is not planned anew for another reason)
    {
        const File other = make(p + "lzw.tif", COMPRESSION_LZW, 60, 16, [](uint64_t){ return Noise; }), one = make(p + "one.tif", COMPRESSION_ZSTD, 60, 16, [](uint64_t){ return Camera; });
        for(const double mb : {30., 45., 60.}){
            read({&other}, out, 500, 1);
            const uint64_t held = used();
            setFree((uint64_t)(mb*(double)MiB));
            stay = true;
            const Went w = read({&one}, out, 0, 1);
            stay = false;
            check(fine(w) && w.isShort && w.counted && w.count < w.wants*3/4 && w.way == "whole", "C1 60 MiB, " + std::to_string((int)mb) + " MiB free beside what the library holds, " + std::to_string(held >> 20) + " MiB in use:" + shown(w));
        }
        unlink(other.path.c_str());
        unlink(one.path.c_str());
    }
    // C2
    for(const double mb : {220.0, 100.0}){
        const Went plain = read({&cam}, out, mb, 1);
        hook("countestimate:33");
        const Went same = read({&cam}, out, mb, 1);
        hook("");
        check(fine(plain) && fine(same) && same.counted && same.most >= 2 && same.batches > plain.batches && (plain.way != "whole" || (same.way == "whole" && same.calls == plain.calls)),
              "C2 with " + std::to_string((int)mb) + " MiB free:" + shown(plain) + "; a third of the estimate:" + shown(same));
    }
    // C3 (the places that the look takes of n strips: (i + 0.5)*n/16)
    for(const uint64_t rows : {(uint64_t)128, (uint64_t)512}){
        const uint64_t n = 128*(Y/rows);
        auto place = [n](const uint64_t s){ for(uint64_t i = 0; i < 16; i++) if((2*i + 1)*n/32 == s) return true; return false; };
        struct Mix { const char* name; std::function<Kind(uint64_t)> kind; };
        for(const Mix &m : std::vector<Mix>{{"dense but where it looks", [&](uint64_t s){ return place(s) ? Light : Dense; }}, {"its last quarter dense", [&](uint64_t s){ return s >= n*3/4 ? Dense : Light; }},
                                            {"a tenth dense, in one place", [&](uint64_t s){ return s >= n/3 && s < n/3 + n/10 ? Dense : Light; }}, {"a tenth dense, scattered", [&](uint64_t s){ return s%10 == 3 ? Dense : Light; }},
                                            {"the ends light", [&](uint64_t s){ return s < n/8 || s >= n*7/8 ? Light : Dense; }}, {"dense", [&](uint64_t){ return Dense; }}}){
            const File f = make(p + "mix.tif", COMPRESSION_ZSTD, 128, rows, m.kind);
            std::string seen, wrong;
            int most = 0;
            for(const uint64_t mb : {90, 140, 200, 260, 300, 340, 400, 480}){
                const Went w = read({&f}, out, (double)mb, 1);
                most = std::max(most, w.most);
                seen += " " + std::to_string(mb) + " " + w.way + " " + std::to_string(w.most);
                if(!fine(w) || w.most > 5 || (w.way == "whole" && w.refused) || (w.way != "room" && w.way != "cpu" && !w.counted)) wrong += " " + std::to_string(mb) + ":" + shown(w);
            }
            check(wrong.empty() && (std::strcmp(m.name, "dense but where it looks") || most >= 2) && (std::strcmp(m.name, "its last quarter dense") || most <= 2),
                  std::string("C3 strips of ") + std::to_string(rows*2) + " KiB, " + m.name + ", MiB free, the way and the most calls a part:" + seen + (wrong.empty() ? "" : ". WRONG" + wrong.substr(0, 1500)));
            unlink(f.path.c_str());
        }
    }
    // (and strips that all take more than nvCOMP names: planned with its figure at most, more calls a part)
    {
        const File f = make(p + "above.tif", COMPRESSION_ZSTD, 64, 128, [](uint64_t){ return Dense; }, 2048, true);
        for(const double mb : {90.0, 150.0, 210.0}){
            const Went w = read({&f}, out, mb, 1);
            check(fine(w) && w.counted && w.count <= w.wants && w.most >= 2 && w.most <= 5, "C3 strips that take more than nvCOMP names, " + std::to_string((int)mb) + " MiB free:" + shown(w));
        }
        unlink(f.path.c_str());
    }
    // C4
    {
        const File deflate = make(p + "deflate.tif", COMPRESSION_ADOBE_DEFLATE, 4, 128, [](uint64_t){ return Camera; });
        const File noise = make(p + "noise.tif", COMPRESSION_ZSTD, 64, 16, [](uint64_t){ return Noise; });
        const File odd = make(p + "odd.tif", COMPRESSION_ZSTD, 64, 16, [](uint64_t){ return Camera; }, 8);
        // (nvCOMP's deflate started)
        read({&deflate}, out, 6000, 1);
        struct Case { const char* name; std::vector<const File*> files; std::string hook; const char* part; bool cpu; };
        for(const Case &c : std::vector<Case>{{"a build that is not known", {&cam}, "nvcount:0", nullptr, false}, {"a cold file", {&cam}, "countcold:0", nullptr, false}, {"deflate beside zstd", {&cam, &deflate}, "", nullptr, false},
                                              {"parts of a size that was set", {&cam}, "", "16", false}, {"strips stored almost as they are", {&noise}, "", nullptr, false}, {"a frame whose need is not known", {&odd}, "", nullptr, true}})
            for(const double mb : {220.0, 100.0, 40.0}){
                noCpu(!c.cpu);
                if(c.part) setenv("CPPTIFF_GPU_PART_MAX_MB", c.part, 1);
                hook("nvcount:0");
                const Went other = read(c.files, out, mb, 1);
                setenv("CPPTIFF_GPU_TEST_FAIL", c.hook.empty() ? "countcold:1" : c.hook.c_str(), 1);
                const Went w = read(c.files, out, mb, 1);
                hook("");
                unsetenv("CPPTIFF_GPU_PART_MAX_MB");
                noCpu(true);
                check(w.ok && w.line && !w.few && !w.counted && w.way == other.way && w.calls == other.calls && w.made == other.made && w.parts == other.parts, std::string("C4 ") + c.name + ", " + std::to_string((int)mb) + " MiB free:" + shown(w) + "; the other build:" + shown(other));
            }
        for(const File* f : {&deflate, &noise, &odd}) unlink(f->path.c_str());
    }
    // C5 (a stack of one part, so that the last strip is known: 48 MiB)
    {
        const File f = make(p + "one.tif", COMPRESSION_ZSTD, 48, 128, [](uint64_t){ return Camera; });
        noCpu(false);
        for(const uint64_t kib : {(uint64_t)0, (uint64_t)128, (uint64_t)4096}){
            hook(kib ? "countreserve:" + std::to_string(kib) : "");
            const uint64_t r = std::max<uint64_t>(1024, kib ? kib : 4096) << 10;
            const std::string name = "C5 " + std::to_string(r >> 10) + " KiB end room" + (kib ? "" : ", no hook");
            const Went plain = read({&f}, out, 140, 1);
            result(-1, 191, 16 + r - 1, 1, 0, 0, -1);
            const Went inside = read({&f}, out, 140, 1);
            resultBack(1);
            result(-1, 191, 17, 1, 0, 0, -1);
            const Went before = read({&f}, out, 140, 1);
            const size_t buffer = outBuffer();
            result(-1, 191, 16, 1, 0, 0, -1);
            const Went mark = read({&f}, out, 140, 1);
            resultBack(0);
            result(-1, -1, 0, 0, 0, 0, -1);
            check(fine(before) && before.way == "whole" && buffer%(2*MiB) == 0 && buffer >= 192*(256*1024 + 16) + r + 16, name + ", the byte before the mark changed, in a buffer of " + std::to_string(buffer) + " bytes:" + shown(before));
            check(fine(plain) && plain.way == "whole" && plain.parts == 1, name + ":" + shown(plain));
            check(fine(inside) && inside.way == "whole", name + ", its last byte changed:" + shown(inside));
            check(!mark.ok && mark.err.find("The GPU decoder failed on") != std::string::npos, name + ", the mark's first:" + shown(mark));
        }
        hook("");
        noCpu(true);
        // C9 (parts of a few strips each)
        setFree(ease);
        gpuReleaseTiffBuffers();
        const File few = make(p + "few.tif", COMPRESSION_ZSTD, 1, 8, [](uint64_t){ return Dense; });
        setenv("CPPTIFF_GPU_STRICT", "1", 1);
        for(const uint64_t kib : {512, 256, 64, 16}){
            pinnedMost(kib << 10);
            const Went a = read({&few}, out, 8, 1);
            pinnedMost(~0ull);
            check(fine(a), "C9 1 MiB in strips of 16 KiB, pinned buffers of at most " + std::to_string(kib) + " KiB:" + shown(a));
        }
        // (parts short of memory, with room between their strips and the end mark: once a part is no bigger than that room, half of its buffers is no less than all of them)
        for(const char* strict : {"0", "1"}) for(const uint64_t kib : {256, 64}){
            setenv("CPPTIFF_GPU_STRICT", strict, 1);
            pinnedMost(kib << 10);
            const Went a = read({&cam}, out, 120, 1);
            pinnedMost(~0ull);
            check(fine(a) && a.counted, "C9 64 MiB, 120 free, pinned buffers of at most " + std::to_string(kib) + " KiB" + (*strict == '1' ? ", strict:" : ":") + shown(a));
        }
        setenv("CPPTIFF_GPU_STRICT", "0", 1);
        // C11
        for(const bool strict : {false, true}){
            setenv("CPPTIFF_GPU_STRICT", strict ? "1" : "0", 1);
            noCpu(false);
            int onGpu = 0, counted = 0, not_ = 0;
            std::string wrong;
            for(uint64_t kib = 0; kib <= 14336; kib += 64){
                const Went w = read({&few}, out, (double)kib/1024, 1);
                (w.batches ? onGpu : not_)++;
                counted += w.counted && w.batches;
                if(w.noRoom || w.few || w.err == "WRONG VALUES" || (!w.ok && !strict)) wrong += " " + std::to_string(kib) + " KiB:" + shown(w);
            }
            check(wrong.empty() && not_ && (!strict || counted), std::string("C11 1 MiB in strips of 16 KiB, 0 to 14 MiB free") + (strict ? ", strict: " : ": ") + std::to_string(onGpu) + " reads by the GPU, " + std::to_string(counted) + " of them planned by the count, " + std::to_string(not_) + " not" + wrong.substr(0, 1200));
        }
        setenv("CPPTIFF_GPU_STRICT", "0", 1);
        noCpu(true);
        unlink(f.path.c_str());
        unlink(few.path.c_str());
    }
    // C12
    {
        noCpu(false);
        for(const uint64_t rows : {(uint64_t)16, (uint64_t)64, (uint64_t)128, (uint64_t)512}){
            const File f = make(p + "way.tif", COMPRESSION_ZSTD, 16, rows, [](uint64_t){ return Camera; });
            int cpu = 0, gpu = 0, counted = 0;
            std::string wrong;
            // (with the build that is not known, a read that is worth the GPU, but of which not even the smallest part has room by the size named, goes by the
            // CPU at once. The same read counted has room, and has to go by the GPU by its count. How many of these, by threads: with 1 and 2 those of 36
            // and 37 MiB, with more the same, or none where the machine has the CPUs that make the CPU the faster way)
            std::map<int, std::string> roomByCount;
            for(const int threads : {1, 2, 4, 16}) for(int mb = 0; mb <= 88; mb++){
                hook("nvcount:0");
                const Went other = read({&f}, out, mb, threads);
                hook("");
                const Went w = read({&f}, out, mb, threads);
                const bool byCpu = other.way == "cpu";
                (byCpu ? cpu : gpu)++;
                counted += w.counted;
                const bool only = byCpu && w.counted && w.way != "cpu";
                if(only) roomByCount[threads] += " " + std::to_string(mb);
                if(!fine(w) || !fine(other) || (only ? !w.batches : byCpu ? w.way != "cpu" || w.counted || w.calls != other.calls || w.made != other.made || w.parts != other.parts : w.way == "cpu"))
                    wrong += " " + std::to_string(threads) + " threads, " + std::to_string(mb) + " MiB:" + shown(w) + "; the other build:" + shown(other);
            }
            for(const int threads : {1, 2, 4, 16}){
                const std::string got = roomByCount[threads];
                if(got != (rows == 16 ? " 36 37" : "") && !(got.empty() && threads > 2)) wrong += " " + std::to_string(threads) + " threads, room by the count only at" + got + " MiB;";
            }
            check(wrong.empty() && cpu && gpu, "C12 16 MiB in strips of " + std::to_string(rows*2) + " KiB, 0 to 88 MiB free, 1 to 16 threads: " + std::to_string(cpu) + " reads by the CPU, " + std::to_string(gpu) + " by the GPU, " +
                  std::to_string(counted) + " of them planned by the count" + (wrong.empty() ? "" : ". WRONG" + wrong.substr(0, 1500)));
            unlink(f.path.c_str());
        }
        noCpu(true);
    }
    // C13 (400 strips of 256 KiB, every fourth one stored whole for 96 of its 128 rows; the look takes the strips at (i + 0.5)*400/16, the 88th among them.
    // sized: zstd's frames say how many bytes they hold)
    for(const bool sized : {true, false}){
        const uint64_t y = 480, z = 100, rows = 128, n = 4;
        File f{p + "whole.tif", std::vector<uint16_t>(X*y*z), y};
        std::mt19937 rnd(3);
        TIFF* const t = TIFFOpen(f.path.c_str(), "w");
        bool ok = t != nullptr, looked = false;
        for(uint64_t i = 0; i < 16; i++) looked = looked || ((2*i + 1)*n*z/32) % n == n - 1;
        for(uint64_t s = 0; ok && s < z; s++){
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)rows);
            for(uint64_t q = 0; ok && q < n; q++){
                std::vector<uint16_t> v(rows*X);
                for(uint64_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((rnd() & 7) ? i%50 + s : rnd() & 255);
                std::copy(v.begin(), v.begin() + (ptrdiff_t)(std::min(rows, y - q*rows)*X), f.v.begin() + (ptrdiff_t)((s*y + q*rows)*X));
                std::vector<char> b(ZSTD_compressBound(v.size()*2));
                ZSTD_CCtx* const c = ZSTD_createCCtx();
                ZSTD_CCtx_setParameter(c, ZSTD_c_contentSizeFlag, sized);
                const size_t got = ZSTD_compress2(c, b.data(), b.size(), v.data(), v.size()*2);
                ZSTD_freeCCtx(c);
                ok = !ZSTD_isError(got) && TIFFWriteRawStrip(t, (uint32_t)q, b.data(), (tmsize_t)got) == (tmsize_t)got;
            }
            ok = ok && TIFFWriteDirectory(t);
        }
        if(t) TIFFClose(t);
        // (whole from what the parts take by the count, and with two of them 8 MiB more or an eighth of it, see takes: two at a time a little below)
        const Went less = read({&f}, out, 90, 1);
        const double from = (double)less.count + std::min(8.0, (double)less.count/8);
        for(const double mb : {90.0, from - 3, from + 3}){
            const Went w = read({&f}, out, mb, 1);
            check(ok && looked && fine(w) && w.counted && w.most == 1 && w.way == (mb > from ? "whole" : "two"), std::string("C13 short last strips stored whole") + (sized ? ", their frames say so, " : ", ") + std::to_string((int)mb) + " MiB free, " + std::to_string((int)from) + " taken:" + shown(w));
        }
        unlink(f.path.c_str());
    }
    // C14
    auto shortLast = [&](const uint64_t z, const bool whole, const uint64_t X = ::X, const uint64_t y = 513, const uint64_t rows = 512){
        File f{p + "last.tif", std::vector<uint16_t>(X*y*z), y};
        std::mt19937 rnd(5);
        TIFF* const t = TIFFOpen(f.path.c_str(), "w");
        bool ok = t != nullptr;
        for(uint64_t s = 0; ok && s < z; s++){
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)rows);
            for(uint64_t q = 0; ok && q*rows < y; q++){
                const uint64_t has = std::min(rows, y - q*rows);
                std::vector<uint16_t> v((whole ? rows : has)*X);
                for(uint64_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((rnd() & 7) ? i%50 + s : rnd() & 255);
                std::copy(v.begin(), v.begin() + (ptrdiff_t)(has*X), f.v.begin() + (ptrdiff_t)((s*y + q*rows)*X));
                std::vector<char> b(ZSTD_compressBound(v.size()*2));
                const size_t got = ZSTD_compress(b.data(), b.size(), v.data(), v.size()*2, 1);
                ok = !ZSTD_isError(got) && TIFFWriteRawStrip(t, (uint32_t)q, b.data(), (tmsize_t)got) == (tmsize_t)got;
            }
            ok = ok && TIFFWriteDirectory(t);
        }
        if(t) TIFFClose(t);
        if(!ok){ std::printf("FAIL no file\n"); std::exit(1); }
        return f;
    };
    for(const bool whole : {false, true}){
        const File f = shortLast(120, whole);
        const std::string name = std::string("C14 120 slices, their last strip of a row ") + (whole ? "stored whole" : "stored as usual");
        hook("countcold:0");
        const Went cold = read({&f}, out, 6000, 1);
        hook("");
        const Went first = read({&f}, out, 6000, 1);
        std::string wrong;
        stay = true;
        for(int i = 2; i <= 10; i++){
            const Went w = read({&f}, out, 6000, 1);
            if(!fine(w) || w.made || w.isShort || w.most > 1 || w.parts != first.parts) wrong += " read " + std::to_string(i) + ":" + shown(w);
        }
        stay = false;
        check(fine(cold) && fine(first) && first.way == "room" && first.counted && first.count + 256 <= first.wants && first.most == 1 && first.made == 4 && first.parts == cold.parts && (double)first.peak < (whole ? 0.75 : 0.55)*(double)cold.peak && wrong.empty(),
              name + ", ten reads: peak " + std::to_string(first.peak >> 20) + " MiB, " + std::to_string(cold.peak >> 20) + " as a cold file;" + shown(first) + (wrong.empty() ? "" : ". WRONG" + wrong));
        // (short of memory by the count as well, down to the CPU)
        std::string seen;
        for(const double mb : {900., 600., 400., 200., 60.}){
            const Went w = read({&f}, out, mb, 1);
            seen += " " + std::to_string((int)mb) + " " + w.way + ",";
            // (900: where the host decodes those strips, and the read is not short: planned by the count all the same. Each part has 256 small frames beside its big
            // strips, once however many calls of nvCOMP it takes, and nvCOMP the memory for them (few); a read that the CPU decodes, none)
            if(w.small != (w.way == "cpu" ? 0 : 256*w.parts)) wrong += " " + std::to_string((int)mb) + ": " + std::to_string(w.small) + " small frames in " + std::to_string(w.parts) + " parts;";
            if(!fine(w) || w.few || (w.isShort && w.kept) || (mb == 900 && (w.isShort || !w.counted))) wrong += " " + std::to_string((int)mb) + ":" + shown(w);
        }
        check(wrong.empty(), name + ", with less free:" + seen + (wrong.empty() ? "" : " WRONG" + wrong));
        // (none where the GPU decodes those strips; and so many that the part's strips leave them no room in nvCOMP's memory: in a call of their own)
        const Went with = read({&f}, out, 900, 1);
        hook("fillers:0");
        const Went without = read({&f}, out, 900, 1);
        hook("fillers:262144");
        const Went lots = read({&f}, out, 900, 1);
        hook("");
        check(!first.small && !cold.small && with.small && !without.small && fine(without) && without.parts == with.parts && without.made == with.made, name + ": " + std::to_string(first.small) + " small frames with plenty of memory, " +
              std::to_string(with.small) + " with 900 MiB, " + std::to_string(without.small) + " by the hook;" + shown(without));
        check(fine(lots) && lots.small == 262144*lots.parts && lots.batches == with.batches + (int)lots.parts, name + ", 262,144 small frames a part:" + shown(lots));
        // (one of them bad, by nvCOMP's report, by its size, by a byte behind it: the read goes to the CPU, as for a strip, which this test does not let it)
        if(!whole) for(const int how : {0, 1, 2}){
            result(-1, 130, 0, how == 2, how == 1 ? 15 : 0, how ? 0 : 12, -1);
            const Went bad = read({&f}, out, 900, 1);
            result(-1, -1, 0, 0, 0, 0, -1);
            check(!bad.ok && bad.err.find("would have been read on the CPU") != std::string::npos && bad.small == 256*bad.parts, name + ", a small frame " + (how == 0 ? "that nvCOMP could not decompress" : how == 1 ? "a byte short" : "with a byte behind it changed") + ": " +
                  (bad.ok ? "read by the GPU" : bad.err));
        }
        unlink(f.path.c_str());
    }
    {
        const File f = shortLast(50, false);
        const Went w = read({&f}, out, 6000, 1);
        hook("nvcount:0");
        const Went other = read({&f}, out, 6000, 1);
        hook("");
        check(fine(w) && w.calls == other.calls && w.made == other.made && w.peak == other.peak, "C14 50 slices, for which nvCOMP names less than 256 MiB more:" + shown(w) + "; the other build:" + shown(other));
        unlink(f.path.c_str());
    }
    // (images so small that a part's memory for nvCOMP, planned by its strips, does not hold its 256 small frames too: they go in as many calls as they need, each given what
    // is counted for its own. At every amount of free memory, and after a read that was refused a buffer, whose buffers are as big as asked, to the byte. The CPU may take a read
    // that finds no room. These two have small frames where the read may use 8 and 4 CPUs, the images after them
    // everywhere)
    {
        const struct { uint64_t x, y, z; double mb; int threads; } shapes[] = {{49, 65, 1, 8.9, 8}, {20, 129, 4, 134, 4}};
        const auto procs = (int(*)())dlsym(RTLD_DEFAULT, "omp_get_num_procs");
        const int cpus = procs ? procs() : 1;
        for(const auto &c : shapes){
            const File f = shortLast(c.z, false, c.x, c.y, 64);
            std::string wrong;
            int with = 0, split = 0, alone = 0, most = 0, onCpu = 0;
            auto one = [&](const double mb, const int refusedAt){
                if(refusedAt >= 0){
                    setFree(ease);
                    gpuReleaseTiffBuffers();
                    setFree((uint64_t)(mb*(double)MiB));
                    stay = true;
                    refuse(refusedAt, 1);
                    read({&f}, out, mb, c.threads);
                    refuse(0, 0);
                }
                const Went w = read({&f}, out, mb, c.threads);
                stay = false;
                if(!w.ok && w.err.find("would have been read on the CPU") != std::string::npos){ onCpu++; return; }
                with += w.small > 0;
                split += w.small && w.batches > (int)w.parts;
                alone += w.lastAlone;
                most = std::max(most, (int)w.most);
                if(!fine(w) || (w.small && w.small != 256*w.parts)) wrong += " " + std::to_string(mb).substr(0, 5) + " MiB, refused " + std::to_string(refusedAt) + ":" + shown(w);
            };
            for(int k = -1; k < 8; k++) one(c.mb, k);
            for(double mb = 7; mb < 11; mb += 0.1) for(const int k : {-1, 2}) one(mb, k);
            check(wrong.empty() && (split || cpus < c.threads), "C14 " + std::to_string(c.z) + " x " + std::to_string(c.y) + " x " + std::to_string(c.x) + ", 64 rows a strip: " + std::to_string(with) + " reads with small frames, " + std::to_string(split) +
                  " in more calls than parts, at most " + std::to_string(most) + " a part, " + std::to_string(alone) + " with one frame alone in a call, " + std::to_string(onCpu) + " by the CPU" + (wrong.empty() ? "" : ". WRONG" + wrong.substr(0, 1500)));
            unlink(f.path.c_str());
        }
    }
    // (and images of every width up to 128, among which are some whose last call holds one small frame alone)
    {
        std::string wrong;
        int with = 0, alone = 0;
        for(uint64_t x = 1; x <= 128; x++){
            const File f = shortLast(1, false, x);
            const Went w = read({&f}, out, 8.9, 1);
            with += w.small > 0;
            alone += w.lastAlone;
            if(!fine(w) || w.small != 256*w.parts) wrong += " " + std::to_string(x) + " wide:" + shown(w);
            unlink(f.path.c_str());
        }
        check(wrong.empty() && with && alone, "C14 images of 1 to 128 x 513: " + std::to_string(with) + " reads with small frames, " + std::to_string(alone) + " with one alone in a call" + (wrong.empty() ? "" : ". WRONG" + wrong.substr(0, 1500)));
    }
    // (and a file whose strips are stored as those frames are, to the byte: strips to the stand-in all the same, and right)
    {
        File f{p + "alike.tif", std::vector<uint16_t>(8*64*4), 64};
        const unsigned char bytes[] = {0x28, 0xB5, 0x2F, 0xFD, 0x20, 16, 0x83, 0, 0, 0};
        TIFF* const t = TIFFOpen(f.path.c_str(), "w");
        bool ok = t != nullptr;
        for(int s = 0; ok && s < 4; s++){
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, 8u); TIFFSetField(t, TIFFTAG_IMAGELENGTH, 64u); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 1u);
            for(uint32_t q = 0; ok && q < 64; q++) ok = TIFFWriteRawStrip(t, q, (void*)bytes, sizeof bytes) == (tmsize_t)sizeof bytes;
            ok = ok && TIFFWriteDirectory(t);
        }
        if(t) TIFFClose(t);
        if(!ok){ std::printf("FAIL no file\n"); std::exit(1); }
        const Went w = read({&f}, out, 6000, 1);
        check(fine(w) && !w.small && w.strips == 256, "C14 256 strips with the bytes of those frames: " + std::to_string(w.strips) + " strips, " + std::to_string(w.small) + " small frames;" + shown(w));
        unlink(f.path.c_str());
    }
    // C10
    {
        std::vector<File> ten;
        for(int i = 0; i < 10; i++) ten.push_back(make(p + "f" + std::to_string(i) + ".tif", COMPRESSION_ZSTD, 8, 16, [](uint64_t){ return Camera; }));
        std::vector<const File*> all;
        for(const File &f : ten) all.push_back(&f);
        const Went w = read(all, out, 250, 1);
        check(fine(w) && w.counted && w.way == "whole", "C10 ten files of 8 MiB:" + shown(w));
        for(const File &f : ten) unlink(f.path.c_str());
    }
    // C8
    for(const double mb : {220.0, 60.0}){
        GpuTiffScratch ask, other;
        ask.askShort = other.askShort = true;
        // (the library's switch, which as shipped says that no read is told, at that question)
        hook("borrow:3");
        const Went w = read({&cam}, out, mb, 1, &ask);
        hook("nvcount:0,borrow:3");
        const Went o = read({&cam}, out, mb, 1, &other);
        hook("");
        if(mb > 100) check(fine(w) && !ask.isShort && w.way == "whole" && fine(o), "C8 asks to be told, 220 MiB free: not told," + shown(w) + "; the other build:" + shown(o));
        else{
            check(!w.ok && ask.isShort && other.isShort && ask.needed == other.needed && ask.needed > ask.least && w.line && w.isShort && !w.borrowed && !w.parts,
                  "C8 with 60 MiB free: told, needs " + std::to_string(ask.needed >> 20) + " MiB, the other build " + std::to_string(other.needed >> 20) + "," + shown(w));
            GpuTiffScratch block;
            block.bytes = ask.needed;
            block.fillBlock = true;
            setFree(ease);
            Ptr b = 0;
            take(&b, block.bytes);
            block.base = (void*)(uintptr_t)b;
            const Went in = read({&cam}, out, mb, 1, &block);
            check(fine(in) && in.borrowed && !in.counted, "C8 and read in the block:" + shown(in));
            release(b);
        }
    }
    // C15
    {
        std::string wrong;
        for(uint64_t y = 2560; y < 2688; y += 4){
            const File f = make(p + "front.tif", COMPRESSION_ZSTD, 8, 4, [](uint64_t){ return Camera; }, 0, false, y);
            const Went w = read({&f}, out, 150, 1);
            if(!fine(w) || !w.counted || w.way != "whole" || w.parts != 1 || w.peak >> 20 != w.count) wrong += " " + std::to_string(y/4 - 600) + ":" + shown(w) + ", peak " + std::to_string(w.peak >> 10) + " KiB;";
            unlink(f.path.c_str());
        }
        check(wrong.empty(), "C15 32 stacks of 40 to 42 MiB, 64 KiB apart, take what was counted" + (wrong.empty() ? "" : ". NOT" + wrong.substr(0, 1500)));
        for(const uint64_t rows : {(uint64_t)4, (uint64_t)512}){
            const File f = make(p + "front.tif", COMPRESSION_ZSTD, 64, rows, [](uint64_t){ return Camera; });
            GpuTiffScratch ask;
            ask.askShort = true;
            hook("borrow:3");
            read({&f}, out, 20, 1, &ask);
            hook("");
            const std::string name = "C15 64 MiB in strips of " + std::to_string(rows*2) + " KiB, a block of the ";
            for(const bool all : {true, false}){
                GpuTiffScratch b;
                b.bytes = all ? ask.needed : ask.least;
                b.fillBlock = true;
                setFree(ease);
                Ptr block = 0;
                take(&block, b.bytes);
                b.base = (void*)(uintptr_t)block;
                const Went in = read({&f}, out, 1, 1, &b);
                check(ask.isShort && fine(in) && in.borrowed && !in.made && b.used <= b.bytes && (all ? b.needed == ask.needed && in.parts == 1 : in.parts > 1) && (rows == 512 || b.bytes - b.used < 64 << 10),
                      name + (all ? "need" : "least") + " told, " + std::to_string(b.bytes >> 10) + " KiB, " + std::to_string(b.used >> 10) + " used, " + std::to_string(b.needed >> 10) + " needed:" + shown(in));
                release(block);
            }
            unlink(f.path.c_str());
        }
        const File d = make(p + "front.tif", COMPRESSION_ADOBE_DEFLATE, 4, 128, [](uint64_t){ return Camera; });
        leastFrontOther();
        const Went w = read({&d}, out, 6000, 1);
        const size_t other = leastFrontOther();
        check(w.ok && w.front == ~(size_t)0 && !other, "C15 deflate alone, " + std::to_string(other) + " bytes in front:" + shown(w));
        unlink(d.path.c_str());
    }
    // C16
    {
        const File f = make(p + "gaps.tif", COMPRESSION_ZSTD, 32, 128, [](uint64_t){ return Camera; }), big = make(p + "gapsbig.tif", COMPRESSION_ZSTD, 48, 128, [](uint64_t){ return Camera; });
        auto least = [](const Went &w){ size_t l = ~(size_t)0; for(const auto &g : w.told) l = std::min(l, g.behind - g.decoded); return l; };
        // (exact: told of just what there is up to the mark at the buffer's end, for every strip)
        auto same = [](const Went &w, const bool exact){
            bool ok = w.told.size() == w.has.size() && !w.told.empty();
            for(size_t i = 0; ok && i < w.told.size(); i++){
                const size_t whole = w.has[i].front + w.has[i].behind, end = whole/16*16 - 16 - w.has[i].front;
                ok = w.told[i].front == w.has[i].front && (exact ? w.told[i].behind == end : w.told[i].behind <= end);
            }
            return ok;
        };
        // (a strip is followed if its headers let it reach past the mark or before the buffer, and only then; and held to its own start)
        auto gate = [](const Went &w){
            std::vector<size_t> looked, followed = w.followed;
            for(const auto &g : w.told){ if(g.looked != (g.on > g.behind || g.back > g.front) || g.on < g.decoded) return false; if(g.looked) looked.push_back(g.front); }
            std::sort(followed.begin(), followed.end());
            return looked == followed && w.heldToStart;
        };
        auto say = [&](const Went &w){ return ", " + std::to_string(w.followed.size()) + " followed, least " + std::to_string(least(w)) + " bytes behind, " + std::to_string(w.told.empty() ? 0 : w.told[0].front) + " in front, " + std::to_string(w.told.size()) + " strips told of," + shown(w); };
        size_t predefined = 0, uneven = 0;
        auto reach = [&](const Went &w, const File &file){
            predefined = uneven = 0;
            const auto should = reaches(file, predefined, uneven);
            bool ok = should.size() == w.told.size();
            for(size_t i = 0; ok && i < should.size(); i++) ok = w.told[i].on == should[i].on && w.told[i].back == should[i].back;
            return ok;
        };
        const size_t gap = ctcuda::endGap, front = ctcuda::frontGap(0);
        auto inFront = [&](const Went &w){ return !w.told.empty() && w.told[0].front == front; };
        hook("gaps:0");
        const Went fresh = read({&f}, out, 600, 1);     // (with more free the strips are read first, see below)
        check(fine(fresh) && gate(fresh) && same(fresh, true) && least(fresh) >= gap + 4*MiB && inFront(fresh), "C16 a new buffer, a quarter bigger" + say(fresh));
        read({&big}, out, 6000, 1);
        stay = true;
        const Went kept = read({&f}, out, 6000, 1);
        stay = false;
        check(fine(kept) && gate(kept) && !kept.made && same(kept, true) && least(kept) > least(fresh) + 8*MiB, "C16 a bigger one kept" + say(kept));
        const Went asked = read({&f}, out, 88, 1);
        check(fine(asked) && gate(asked) && asked.way == "whole" && same(asked, true) && least(asked) >= gap && least(asked) < gap + 4*MiB + 32, "C16 one of the bytes asked" + say(asked));
        const Went first = read({&f}, out, 6000, 1);
        check(fine(first) && gate(first) && same(first, false) && least(first) >= gap && least(first) < gap + 64 && inFront(first), "C16 strips read before the buffers are made" + say(first));
        check(reach(first, f), "C16 how far each strip could reach, as worked out from the file");
        check(!first.followed.empty() && first.followed.size() < first.told.size() && fresh.followed.empty(), "C16 of those the last ones followed, for the room behind, and none in a new buffer");
        hook("follow:0");
        const Went refusedOne = read({&f}, out, 6000, 1);
        check(!refusedOne.ok && refusedOne.err.find("would have been read on the CPU") != std::string::npos && !refusedOne.batches, "C16 a strip refused as it is followed: the read is the CPU's" + shown(refusedOne));
        // (and one refused by what is in it: a sound frame that comes out a row short, its size not told, as the last strip, which its headers let in and its sequences do not)
        {
            const File cut = make(p + "gapscut.tif", COMPRESSION_ZSTD, 32, 128, [](uint64_t){ return Camera; });
            const size_t bytes = 127*X*2;
            std::vector<char> b(ZSTD_compressBound(bytes));
            ZSTD_CCtx* const c = ZSTD_createCCtx();
            ZSTD_inBuffer in{cut.v.data() + cut.v.size() - 128*X, bytes, 0};
            ZSTD_outBuffer o{b.data(), b.size(), 0};
            ZSTD_compressStream2(c, &o, &in, ZSTD_e_continue);
            const bool ended = !ZSTD_compressStream2(c, &o, &in, ZSTD_e_end);
            ZSTD_freeCCtx(c);
            TIFF* const t = TIFFOpen(cut.path.c_str(), "r+");
            const bool made = ended && t && TIFFSetDirectory(t, 31) && TIFFWriteRawStrip(t, 3, b.data(), (tmsize_t)o.pos) == (tmsize_t)o.pos;
            if(t) TIFFClose(t);
            hook("gaps:0");
            for(const bool flip : {false, true}){
                const Went w = read({&cut}, out, 6000, 1, nullptr, flip);
                const bool last = w.told.size() == 128 && w.told.back().looked && std::count(w.followed.begin(), w.followed.end(), w.told.back().front) == 1;
                check(made && last && !w.ok && w.err.find("would have been read on the CPU") != std::string::npos && !w.batches, std::string("C16 a last strip whose frame comes out a row short, ") + (flip ? "MATLAB's order" : "the file's order") +
                      ": followed, refused, and the read is the CPU's" + shown(w));
            }
            unlink(cut.path.c_str());
        }
        hook("follow:0");
        stay = true;
        read({&big}, out, 6000, 1);
        const Went stays = read({&f}, out, 6000, 1);
        stay = false;
        check(fine(stays) && stays.batches, "C16 none to follow, none refused" + shown(stays));
        hook("gaps:0");
        // (strips of a row, whose offsets' table is the predefined one, which has a code of 512 MiB: none of them goes that far)
        const File row = make(p + "gapsrow.tif", COMPRESSION_ZSTD, 4, 1, [](uint64_t){ return Again; });
        read({&big}, out, 6000, 1);
        stay = true;
        const Went rows = read({&row}, out, 6000, 1);
        stay = false;
        const bool right = reach(rows, row);
        check(fine(rows) && gate(rows) && right && rows.told.size() == 4*Y && rows.followed.empty() && predefined > 2*Y, "C16 strips of a row, the offsets that they use, " + std::to_string(predefined) + " with the predefined table" + say(rows));
        check(predefined && !uneven, "C16 and the sequences of each of these come out even, but not with one more or less, nor without a byte" + (uneven ? ": NOT " + std::to_string(uneven) : std::string()));
        unlink(row.path.c_str());
        // (a sound frame of 3700 bytes, its size not told, as a strip of 2048. Its headers' check refuses it, so nothing of it is followed)
        {
            const File less = make(p + "gapsless.tif", COMPRESSION_ZSTD, 1, 1, [](uint64_t){ return Camera; });
            std::vector<uint8_t> v(3700), z(ZSTD_compressBound(3700));
            std::mt19937 r(3);
            for(size_t i = 0; i < v.size(); i++) v[i] = i < 1200 || (i >= 3000 && i < 3100) ? (uint8_t)r() : v[i - (i < 3000 ? 600 : 3100)];
            ZSTD_CCtx* const c = ZSTD_createCCtx();
            ZSTD_CCtx_setParameter(c, ZSTD_c_contentSizeFlag, 0);
            z.resize(ZSTD_compress2(c, z.data(), z.size(), v.data(), v.size()));
            ZSTD_freeCCtx(c);
            size_t blocks = 0, before = 0, after = 0;
            reaches(less, blocks, before);
            TIFF* const t = TIFFOpen(less.path.c_str(), "r+");
            const bool made = t && TIFFWriteRawStrip(t, (uint32_t)Y - 1, z.data(), (tmsize_t)z.size()) == (tmsize_t)z.size();
            if(t) TIFFClose(t);
            reaches(less, blocks, after);      // (the one whose sequences do not all stay in a strip)
            read({&big}, out, 6000, 1);
            stay = true;
            const Went w = read({&less}, out, 6000, 1);
            stay = false;
            check(made && !before && after == 1 && !w.ok && w.err.find("would have been read on the CPU") != std::string::npos && w.followed.empty() && w.told.size() == Y && !w.batches,
                  "C16 a frame longer than its strip: refused by its headers' check, " + std::to_string(w.followed.size()) + " followed, " + std::to_string(w.told.size()) + " strips told of," + shown(w));
            unlink(less.path.c_str());
        }
        // (strips of 2 MiB that repeat what lies 1.25 MiB back: the first one's offsets could go back before the buffer)
        const File far = make(p + "gapsfar.tif", COMPRESSION_ZSTD, 8, 1024, [](uint64_t){ return Again; }, 0, false, 1024);
        read({&big}, out, 6000, 1);
        stay = true;
        const Went back = read({&far}, out, 6000, 1);
        stay = false;
        check(fine(back) && gate(back) && !back.made && back.followed.size() == 1 && back.told.size() == 8 && back.told[0].looked && back.told[0].back > front && back.told[0].on <= back.told[0].behind && reach(back, far),
              "C16 the first of strips with far offsets followed, for the room in front" + say(back) + ", up to " + std::to_string(back.told.empty() ? 0 : back.told[0].back) + " back");
        // (a block one of whose tables is not known, whatever the others say: its frame does not count as staying in, however much room there is)
        {
            using namespace gpucount_zstdcheck;
            std::string wrong;
            for(int unread = -1; unread < 3; unread++){
                SeqTables t;
                SeqTable* const all[3] = {&t.literals, &t.offsets, &t.matches};
                for(int k = 0; k < 3; k++){ all[k]->set(SeqTable::Predefined, nullptr, 0); if(k != unread) all[k]->names(k == 0 ? Literals : k == 1 ? Offsets : Matches, 6); }
                Reach reach;
                reach.block(100, 10, t, 0);
                if(reach.staysIn((uint64_t)1 << 40, (uint64_t)1 << 41) != (unread < 0)) wrong += " " + std::to_string(unread);
            }
            check(wrong.empty(), "C16 a block with a table that is not known: its strip is followed wherever it lies" + wrong);
        }
        // (in every way that a part's strips are read, in the file's order and in MATLAB's: the same strips are followed, and one refused sends its read to the CPU. Strips
        // whose offsets go far back, the first of each part followed, and others, the last ones)
        const auto startAt = (void(*)(size_t))fn(nv, "fake_start");
        const auto noMemory = (void(*)(int))fn(nv, "fake_nomemory");
        const File deep = make(p + "gapsdeep.tif", COMPRESSION_ZSTD, 40, 1024, [](uint64_t){ return Again; }, 0, false, 1024);
        for(const bool flip : {false, true}) for(const int with : {0, 1, 2}){
            // (1: nvCOMP started by each read; 2: a part that finds no memory for the kernels, and goes again)
            const bool starts = with == 1;
            std::string seen, wrong;
            int ways = 0, followed = 0;
            for(const File* g : {&deep, &f}) for(double mb = 28; mb <= 6000; mb = mb < 76 ? mb + 12 : mb < 300 ? mb + 36 : mb*2.4){
                std::string said;
                for(const bool refuse : {false, true}){
                    if(refuse && said.empty()) continue;
                    if(starts){ reset(); startAt(40*MiB); out = output(128*MiB); }
                    hook(refuse ? "gaps:0,follow:0" : "gaps:0");
                    noCpu(refuse);
                    noMemory(with == 2);
                    const Went w = read({g}, out, mb, 1, nullptr, flip);
                    if(!refuse){
                        if(!fine(w) || !gate(w)) wrong += " " + std::to_string((int)mb) + ":" + say(w);
                        if(!w.followed.empty() && w.batches){ said = w.way; ways++; followed += (int)w.followed.size(); if(seen.find(w.way) == std::string::npos) seen += " " + w.way; }
                    }
                    else if(w.ok || w.err.find("would have been read on the CPU") == std::string::npos) wrong += " " + std::to_string((int)mb) + " refused:" + say(w);
                }
            }
            startAt(0);
            noMemory(0);
            if(starts){ reset(); out = output(256*MiB); }
            noCpu(true);
            check(wrong.empty() && ways > 4 && seen.find("one") != std::string::npos && (with == 2 || seen.find("room") != std::string::npos), std::string("C16 the same with any amount of free memory, ") + (flip ? "MATLAB's order" : "the file's order") +
                  (starts ? ", nvCOMP started by each read" : with ? ", a part of each read done again" : "") + ": " + std::to_string(ways) + " reads with " + std::to_string(followed) + " followed, by way of" + seen + (wrong.empty() ? "" : ". WRONG" + wrong.substr(0, 1500)));
        }
        unlink(deep.path.c_str());
        // (three files in a call, strips followed in the last two alone: these are the CPU's when refused, the first one is not)
        {
            const File one = make(p + "gapsone.tif", COMPRESSION_ZSTD, 1, 128, [](uint64_t){ return Camera; }), two = make(p + "gapstwo.tif", COMPRESSION_ZSTD, 1, 128, [](uint64_t){ return Camera; });
            hook("gaps:0");
            const Went all = read({&f, &one, &two}, out, 6000, 1);
            size_t in[3] = {0, 0, 0};
            const size_t a = front + f.v.size()*2, b = a + one.v.size()*2;
            for(const size_t at : all.followed) in[at < a ? 0 : at < b ? 1 : 2]++;
            hook("gaps:0,follow:0");
            noCpu(false);
            const Went w = read({&f, &one, &two}, out, 6000, 1);
            noCpu(true);
            check(fine(all) && gate(all) && !in[0] && in[1] && in[2] && !all.onCpu && w.ok && w.onCpu == 2 && w.batches, "C16 three files, " + std::to_string(in[0]) + ", " + std::to_string(in[1]) + " and " + std::to_string(in[2]) +
                  " of their strips followed, and refused: " + std::to_string(w.onCpu) + " read by the CPU" + say(w));
            unlink(one.path.c_str()); unlink(two.path.c_str());
        }
        hook("gaps:0");
        unlink(far.path.c_str());
        GpuTiffScratch ask, b;
        ask.askShort = true;
        hook("borrow:3");
        read({&f}, out, 20, 1, &ask);
        hook("gaps:0");
        b.bytes = ask.needed + 8*MiB;
        b.fillBlock = true;
        setFree(ease);
        Ptr block = 0;
        take(&block, b.bytes);
        b.base = (void*)(uintptr_t)block;
        const Went lent = read({&f}, out, 1, 1, &b);
        // (the part's stored strips lie in front of its decoded ones there, and its other buffers behind)
        bool inside = lent.told.size() == lent.has.size() && !lent.told.empty();
        for(size_t i = 0; inside && i < lent.told.size(); i++) inside = lent.told[i].front <= lent.has[i].front && lent.told[i].behind + 16 <= lent.has[i].behind;
        check(ask.isShort && fine(lent) && gate(lent) && lent.borrowed && inside && least(lent) >= gap && least(lent) < gap + 4*MiB + 16 && inFront(lent), "C16 lent memory" + say(lent));
        release(block);
        hook("");
        unlink(f.path.c_str()); unlink(big.path.c_str());
    }
    // C17 (what a part keeps however small it is cut counts whole where the share that has room is worked out: else a plan whose parts find no room, for a read that the CPU
    // takes in the end all the same)
    {
        const File f = make(p + "row.tif", COMPRESSION_ZSTD, 16, 1, [](uint64_t){ return Camera; });
        const Went w = read({&f}, out, 36.5, 1);
        check(fine(w) && w.way == "cpu" && w.parts == 1 && !w.counted, "C17 strips of a row, no room for the smallest part" + shown(w));
        unlink(f.path.c_str());
    }
    // C18 (this program is linked to the library, whose variables for each thread come out of that thread's stack)
    {
        const File f = make(p + "stack.tif", COMPRESSION_ZSTD, 32, 128, [](uint64_t){ return Camera; });
        auto on = [](const size_t bytes, std::function<void()> work){
            pthread_attr_t a;
            pthread_attr_init(&a);
            pthread_t t;
            const bool started = !pthread_attr_setstacksize(&a, bytes) && !pthread_create(&t, &a, [](void* w) -> void* { (*(std::function<void()>*)w)(); return nullptr; }, &work);
            if(started) pthread_join(t, nullptr);
            pthread_attr_destroy(&a);
            return started;
        };
        bool ran = false;
        const bool least = on((size_t)PTHREAD_STACK_MIN, [&]{ ran = true; });
        check(least && ran, "C18 a thread with the smallest stack there is, " + std::to_string((size_t)PTHREAD_STACK_MIN >> 10) + " KiB, starts");
        Went w{};
        hook("gaps:0");
        const bool small = on((size_t)PTHREAD_STACK_MIN + ((size_t)64 << 10), [&]{ setCtx(ctx); w = read({&f}, out, 6000, 1); });
        hook("");
        check(small && fine(w) && w.batches && !w.followed.empty(), "C18 one with 64 KiB more reads, some strips followed" + shown(w));
        unlink(f.path.c_str());
    }
    // C19
    {
        std::unique_ptr<gpucount_zstdcheck::FollowTables> tables(new gpucount_zstdcheck::FollowTables());
        const zstdagree::Result a = zstdagree::compare([&](const uint8_t* const f, const size_t n, const uint64_t size, uint64_t &made){
            gpucount_zstdcheck::Followed how{};
            const bool ok = gpucount_zstdcheck::followFrame(f, n, size, *tables, 0, &how);
            made = how.at;
            return ok;
        }, 400);
        check(a.ok(), "C19 following a frame's sequences, as zstd's own decoder says: " + a.text());
    }
    // C6
    for(const int threads : {4, 8}) for(const uint64_t mb : {200, 400, 800}){
        std::vector<Ptr> outs;
        for(int t = 0; t < threads; t++) outs.push_back(output(cam.v.size()*2));
        gpuReleaseTiffBuffers();
        setFree(mb*MiB);
        const uint64_t before = used();
        std::vector<std::string> bad((size_t)threads);
        for(int k = 0; k < rounds; k++){
            std::vector<std::thread> all;
            for(int t = 0; t < threads; t++) all.emplace_back([&, t]{
                setCtx(ctx);
                std::memset((void*)outs[(size_t)t], 1, cam.v.size()*2);
                std::string err;
                if(gpuReadTiff({GpuTiffRead{cam.path, {}, (void*)(uintptr_t)outs[(size_t)t]}}, false, nullptr, 1, err)) bad[(size_t)t] += " " + err.substr(0, 200);
                else if(std::memcmp((void*)outs[(size_t)t], cam.v.data(), cam.v.size()*2)) bad[(size_t)t] += " WRONG VALUES";
            });
            for(std::thread &t : all) t.join();
        }
        std::string wrong;
        for(const std::string &b : bad) wrong += b;
        gpuReleaseTiffBuffers();
        const uint64_t after = used();
        check(wrong.empty() && after <= before, "C6 " + std::to_string(threads) + " threads, " + std::to_string(mb) + " MiB free, " + std::to_string(rounds) + " rounds: " + std::to_string((after - std::min(after, before)) >> 10) + " KiB more taken after" + wrong.substr(0, 800));
        for(const Ptr o : outs) release(o);
    }
    // C7 (noise: strips stored whole, whose cut parts find no room beside the buffers of the part as it was, unless those go)
    for(const int codec : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE, COMPRESSION_LZW}) for(const uint64_t rows : {(uint64_t)256, (uint64_t)64}) for(const Kind kind : {Camera, Noise}){
        if(kind == Noise && (codec != COMPRESSION_ZSTD || rows != 256)) continue;
        const File f = make(p + "gap.tif", codec, 8, rows, [kind](uint64_t){ return kind; });
        const std::string name = std::string(codec == COMPRESSION_ZSTD ? "zstd" : codec == COMPRESSION_LZW ? "LZW" : "deflate") + ", 8 MiB in strips of " + std::to_string(rows*2) + " KiB" + (kind == Noise ? ", noise" : "");
        for(const char* h : {"", "nvcount:0"}){
            if(*h && codec != COMPRESSION_ZSTD) continue;
            hook(h);
            read({&f}, out, 6000, 1);
            setenv("CPPTIFF_GPU_STRICT", "1", 1);
            double from = 0;
            std::string wrong;
            for(double mb = 1; mb <= 48; mb += 0.25){
                const Went w = read({&f}, out, mb, 2);
                if(w.ok && !from) from = mb;
                if((from > 0 && !w.ok) || w.few || w.noRoom || w.err == "WRONG VALUES") wrong += " " + std::to_string(mb).substr(0, 5) + shown(w);
            }
            setenv("CPPTIFF_GPU_STRICT", "0", 1);
            check(from > 0 && wrong.empty(), "C7 " + name + (*h ? ", another build" : "") + ", strict: works from " + std::to_string(from).substr(0, 5) + " MiB free on" + (wrong.empty() ? "" : ". NOT with" + wrong.substr(0, 1200)));
        }
        hook("");
        // (two at once, not strict)
        std::string wrong;
        const Ptr outs[2] = {output(f.v.size()*2), output(f.v.size()*2)};
        for(double mb = 4; mb <= 64; mb += 1.75){
            gpuReleaseTiffBuffers();
            setFree((uint64_t)(mb*(double)MiB));
            std::string err[2];
            std::vector<std::thread> two;
            for(int t = 0; t < 2; t++) two.emplace_back([&, t]{
                setCtx(ctx);
                std::memset((void*)outs[t], 1, f.v.size()*2);
                if(!gpuReadTiff({GpuTiffRead{f.path, {}, (void*)(uintptr_t)outs[t]}}, false, nullptr, 1, err[t]) && std::memcmp((void*)outs[t], f.v.data(), f.v.size()*2)) err[t] = "WRONG VALUES";
            });
            for(std::thread &t : two) t.join();
            for(const std::string &x : err) if(!x.empty()) wrong += " " + std::to_string(mb).substr(0, 5) + " " + x.substr(0, 200);
        }
        check(wrong.empty(), "C7 " + name + ", two threads at once" + wrong.substr(0, 1000));
        for(const Ptr o : outs) release(o);
        unlink(f.path.c_str());
    }
    // C4, the read that starts nvCOMP (last: the driver's context is reset for it)
    {
        reset();
        const Ptr again = output(64*MiB);
        const Went first = read({&cam}, again, 220, 1), next = read({&cam}, again, 220, 1);
        check(fine(first) && !first.counted && fine(next) && next.counted, "C4 the read that starts nvCOMP:" + shown(first) + "; the next one:" + shown(next));
    }
    for(const File* f : {&cam, &big}) unlink(f->path.c_str());
    unlink((dir + "/line.txt").c_str());
    {
        long few = 0;
        const long n = countedCalls(&few);
        check(n > 1000 && !few, "every call of nvCOMP for zstd strips in this test, " + std::to_string(n) + ", given at least what its frames are counted to take: " + std::to_string(few) + " given less");
    }
    std::printf("%d of %d GPU count checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
