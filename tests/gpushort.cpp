// GPU reads with too little GPU memory, down to none, without a GPU: tests/fakecuda.cpp stands in for the driver (device memory is
// host memory with a limit; the reads' kernels run on the CPU) and tests/fakenvcomp6.cpp for nvCOMP. Usage: gpuShortTest <folder>;
// needs the environment CMakeLists.txt gives its test.
//   R1 a read of any codec and layout at any free memory, 0 included: right, with nothing refused where it goes to the CPU
//   R2 such a read makes no GPU buffer, and frees those the reads before it kept: as it runs no more is taken than before it, and
//      after it none
//   R3 the GPU keeps the parts that it decodes sooner: with few CPUs, in parts that fit
//   R4 the memory back: the next read is made on the GPU again
//   R5 CPPTIFF_GPU_STRICT=1: the sized error
//   R6 several reads at once with changing free memory: right
//   R7 strips of whole rows are copied into the output in one piece a part, however small the strips and whatever a row's bytes; the
//      kernels place all that is to be moved about (MATLAB's layout). Each right, and with no GPU buffer
//   R8 of the reads short of GPU memory only those whose strips are copied so do without GPU buffers, and those of zstd strips of one
//      sample a pixel in MATLAB's layout: where else the kernels have to place them (MATLAB's layout, narrow tiles) the read has small
//      parts on the GPU while they fit. None is kept by either
//   R9 several files in a call, of other types and layouts (planes, tiles wider than the image, the other byte order, a predictor, rows of an
//      odd number of bytes), whose outputs do not lie one after the other: right by every way, and nothing written between the outputs.
//      And two whose outputs touch, each an allocation of its own, which no copy may span
//   R10 pinned memory refused above a size, as a full GPU may refuse it: the read right in smaller parts, down to a strip; refused
//      altogether: an error that says so, no buffer kept, and the next read right once there is some
//   R11 a read told it is short that then fills a block: right, through the pinned memory that the read of a caller that lends nothing makes,
//      in pieces, none made by the read in the block; strips decoded by the GPU and moved about by its kernels, a strip bigger than half
//      of that memory, and tables bigger than half of it
//   R15 the pinned buffers of a read short of memory: one for its small parts on the GPU, two where not even its smallest part has room, and
//      no other where the driver refuses what it reports free
//   R16 the least block that such a read asks for holds its smallest part, a strip bigger than all that is free
//   R17 one that fails keeps no GPU buffer
//   R18 a part that finds no pinned memory for its slot goes through the other slot's buffer that holds it
//   R19 a copy into a block that does not end: the error after one time limit, not two; and none is made before the caller's work before the read has ended
//   R20 (with keep: gpuShortTest <folder> keep, with CPPTIFF_GPU_KEEP_MB=128) strips that only the CPU decodes, each more than half of that: no pinned
//      buffer of theirs is kept by a short read, nor by one in a block
//   R22 a read short of memory whose pinned buffers are refused: in parts of what is given, not of a tile each
//   R23 one that fails while another call is under way leaves no GPU buffer with its slot: all are freed as that call ends
//   R24 (with keep) what a short read keeps follows the pinned buffers it made as it was found short, not its parts: none after a strip too
//      big for that, though a smaller one of the same call could keep its own
//   R25 (with keep) a read that makes only pinned buffers anew asks the driver for no free memory, as one that makes none: right, with no GPU
//      buffer made or refused, also where other code took the GPU's memory since. One that needs a GPU buffer asks before it makes it
//   R26 (gpuShortTest <folder> clock) a read or a write that finds no room for a buffer on a GPU that has stopped: the error after one time limit, its slot set aside, and no free or
//      load of a module made behind the looks at the kernels' memory that it queued, also where it had nothing to free, so that no later call or
//      gpuReleaseTiffBuffers waits for them either. The next call is right once the GPU goes on. No limit runs while the caller's work before the call does,
//      and a call that fails with nothing to free and nothing queued does not wait for that work
//   R27 a read asked to say whether it is short says so while its caller's work before it goes on: a caller that lends it memory then has its file read beside
//      that work
//   R28 a read whose parts go through one pinned buffer, in pieces, beside another call, where a read that has ended left GPU buffers that would hold them
//      and a smaller pinned one: right, and nothing written past a pinned buffer (behind which the stand-in keeps memory that nothing may touch)
//   R29 (with clock) the reads after one that started nvCOMP by the smaller count, where the count in full would not have: one that the CPU decodes sooner is planned as
//      if nvCOMP had not started, until a read for which the count in full had room has come by
//   R33 (with clock) after such a start a read with a GpuTiffScratch and no block that goes by the CPU is told what the GPU's way takes, which a block then holds, and
//      not that nvCOMP's start was short
//   R34 (with clock) one that started both zstd's and deflate's decompressor so, or deflate's alone: the reads after it go as in R29
//   R35 (with clock) reads with a GpuTiffScratch and no block, the first of which finds that start short once its stream is made: the next go the same way by what it
//      found, the second with one look at the free memory and the third with none
//   R36 (with clock) a call of a zstd and a deflate file, whose first read makes buffers that its last finds no room beside: the reads after it go the way of reads with none
//   R30, R32 (with clock) a read that the smaller count does not help goes as without it, in parts and whole: by the free memory asked before its call made its stream
//   R12 a read that fails with copies queued, by the CPU's way and in a block, returns once they are made: nothing is written after it
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "oldquestion.h"
#include "gpuwritetiff.h"
#include "parallelwritetiff.h"
#include "helperfunctions.h"
#include "tiffio.h"
typedef unsigned long long Ptr;
static int total_ = 0, failures = 0;
static void check(const bool ok, const std::string &what){
    total_++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    alarm(600);
}
static void endless(int){
    const char t[] = "FAIL the check after the last line above does not end\n";
    if(write(1, t, sizeof t - 1)){}
    _exit(1);
}
int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".", part = argc > 2 ? argv[2] : "";
    hooks("");
    // (a read that goes on without end fails the test: 10 minutes for each check, set anew by the one before)
    std::signal(SIGALRM, endless);
    alarm(600);
    void* lib = dlopen("libcuda.so.1", RTLD_NOW);
    auto fn = [&](const char* n){ return lib ? dlsym(lib, n) : nullptr; };
    const auto setFree = (void(*)(uint64_t))fn("fake_free");
    const auto used = (uint64_t(*)())fn("fake_used"), peak = (uint64_t(*)())fn("fake_peak");
    const auto refused = (long(*)())fn("fake_refused"), made = (long(*)())fn("fake_allocs");
    const auto allow = (void(*)(long))fn("fake_allow");
    const auto pinned = (void(*)(uint64_t))fn("fake_pinned");
    const auto late = (void(*)(int))fn("fake_late");
    const auto pinnedHeld = (uint64_t(*)())fn("fake_pinnedheld");
    const auto freedInUse = (long(*)())fn("fake_freedinuse");
    long earlyAll = 0;
    const auto split = (void(*)(Ptr, size_t))fn("fake_split");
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
    // (every copy as late as a GPU's may be: what a read does not wait for is not there, and a buffer filled again too soon shows)
    late(1);
    const uint64_t MiB = 1 << 20, x = 1024, y = 512, ease = 6144*MiB;
    // (an output, made with plenty free)
    auto output = [&](Ptr &p, const size_t n){
        setFree(ease);
        if(take(&p, n)){ std::printf("FAIL no output\n"); std::exit(1); }
    };
    struct File { std::string path; std::vector<uint16_t> v; bool flip; };
    auto stack = [&](const std::string &name, const uint64_t z, const bool flip, const char* codec, const int kind){
        File f{dir + "/" + name + ".tif", std::vector<uint16_t>(x*y*z), flip};
        for(size_t i = 0; i < f.v.size(); i++) f.v[i] = (uint16_t)((i/(size_t)(3 + kind) + i%13)*2654435761u >> (20 + kind%3 + (i >> 24)%3));
        if(writeTiffParallelHelper(f.path.c_str(), f.v.data(), 16, "w", x, y, z, 0, flip, codec, 1, 0, 1)){ std::printf("FAIL no file\n"); std::exit(1); }
        return f;
    };
    auto read = [&](const File &f, const Ptr out, std::string &err, const int threads = 2){
        std::memset((void*)out, 1, f.v.size()*2);
        return askedRead({GpuTiffRead{f.path, {}, (void*)(uintptr_t)out}}, f.flip, nullptr, threads, err) == 0 && !std::memcmp((void*)out, f.v.data(), f.v.size()*2);
    };
    // (who decodes the parts of a short read: "shortread:0" the GPU where any has room, "shortread:1" the CPUs, "" as it is chosen)
    // (and lzwborrows:0 always, so that LZW reads ask for a block too: most of what is tried here with one is the same for every kind of strips)
    auto who = [&](const std::string &hook){ hooks(((hook.empty() ? "" : hook + ",") + "lzwborrows:0")); };
    who("");
    // (what f's stderr says)
    auto printed = [&](auto f){
        const std::string path = dir + "/gpushort.txt";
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
    // (files of a strip a slice, of so many MiB each: small once stored, or noise)
    struct Strips { std::string path; std::vector<std::vector<uint8_t>> v; };
    auto stripFile = [&](const std::string &name, const int codec, const std::vector<int> &sizes, const bool noise, const size_t unit = 1 << 20){
        Strips f{dir + "/" + name + ".tif", {}};
        TIFF* t = TIFFOpen(f.path.c_str(), "w");
        uint32_t n = 1;
        for(const int m : sizes){
            f.v.emplace_back((size_t)m*unit);
            for(size_t i = 0; i < f.v.back().size(); i++){
                if(noise){ n ^= n << 13; n ^= n >> 17; n ^= n << 5; }
                f.v.back()[i] = (uint8_t)(noise ? n : (i >> 12) + f.v.size()*(i%7 == 0));
            }
            if(!t) break;
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, 8192u); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)(m*unit/8192)); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 8);
            TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)(m*unit/8192)); TIFFSetField(t, TIFFTAG_COMPRESSION, codec); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            if(TIFFWriteEncodedStrip(t, 0, f.v.back().data(), (tmsize_t)f.v.back().size()) < 0){ std::printf("FAIL no file\n"); std::exit(1); }
            TIFFWriteDirectory(t);
        }
        if(!t){ std::printf("FAIL no file\n"); std::exit(1); }
        TIFFClose(t);
        return f;
    };
    // (the same of tiles: slices of 4096 x 3072 bytes, noise, in two zstd tiles each)
    auto tileFile = [&](const std::string &name, const int slices){
        Strips f{dir + "/" + name + ".tif", {}};
        TIFF* t = TIFFOpen(f.path.c_str(), "w");
        uint32_t n = 1;
        const size_t w = 4096, h = 3072, tw = w/2;
        for(int z = 0; z < slices && t; z++){
            f.v.emplace_back(w*h);
            for(uint8_t &q : f.v.back()){ n ^= n << 13; n ^= n >> 17; n ^= n << 5; q = (uint8_t)n; }
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)w); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)h); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 8);
            TIFFSetField(t, TIFFTAG_TILEWIDTH, (uint32_t)tw); TIFFSetField(t, TIFFTAG_TILELENGTH, (uint32_t)h); TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD);
            TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            for(size_t k = 0; k < 2; k++){
                std::vector<uint8_t> tile(tw*h);
                for(size_t y = 0; y < h; y++) std::memcpy(&tile[y*tw], &f.v.back()[y*w + k*tw], tw);
                if(TIFFWriteEncodedTile(t, (uint32_t)k, tile.data(), (tmsize_t)tile.size()) < 0){ std::printf("FAIL no file\n"); std::exit(1); }
            }
            TIFFWriteDirectory(t);
        }
        if(!t){ std::printf("FAIL no file\n"); std::exit(1); }
        TIFFClose(t);
        return f;
    };
    // (a call that reads the slices of such files, each file's one after the other in out, each slice in MATLAB's layout with flip; whether
    // they came out right)
    auto readStrips = [&](const std::vector<const Strips*> &files, const Ptr out, GpuTiffScratch* s, const bool flip = false, const int threads = 2){
        std::vector<GpuTiffRead> reads;
        uint64_t at = 0;
        for(const Strips* f : files){
            reads.push_back(GpuTiffRead{f->path, {}, (void*)(uintptr_t)(out + at)});
            for(const auto &q : f->v) at += q.size();
        }
        std::memset((void*)out, 1, at);
        e.clear();
        if(askedRead(reads, flip, nullptr, threads, e, s)) return false;
        at = 0;
        for(const Strips* f : files) for(const auto &q : f->v){
            const size_t w = 8192, h = q.size()/w;
            const uint8_t* const got = (const uint8_t*)(uintptr_t)(out + at);
            bool right = flip || !std::memcmp(got, q.data(), q.size());
            if(flip) for(size_t y0 = 0; y0 < h; y0 += 64) for(size_t x0 = 0; x0 < w; x0++) for(size_t y1 = y0; y1 < std::min(h, y0 + 64); y1++) right = right && got[x0*h + y1] == q[y1*w + x0];
            if(!right){ e = "wrong values"; return false; }
            at += q.size();
        }
        return true;
    };
    const auto pinnedSize = (uint64_t(*)(int))fn("fake_pinnedsize");
    const auto pinnedRefuse = (void(*)(long, long))fn("fake_pinnedrefuse"), refuse = (void(*)(long, long))fn("fake_refuse");
    const auto hang = (void(*)(int))fn("fake_hang"), holdOn = (void(*)(int))fn("fake_hold");
    const auto only = (void(*)(void*))fn("fake_only");
    const auto newStream = (int(*)(void**, unsigned))fn("cuStreamCreate");
    const auto wipe = (int(*)(Ptr, unsigned char, size_t, void*))fn("cuMemsetD8Async");
    void* callers = nullptr;
    newStream(&callers, 1);
    const auto isHeld = (int(*)())fn("fake_held");
    auto pinnedNow = [&]{ std::string t; for(int i = 0; const uint64_t n = pinnedSize(i); i++) t += (i ? ", " : "") + std::to_string(n >> 20); return t.empty() ? std::string("none") : t + " MiB"; };
    // (of 1 MiB and more: a few of some bytes, which kernels take their arguments from, stay from read to read)
    auto buffers = [&]{ int n = 0; for(int i = 0; const uint64_t b = pinnedSize(i); i++) n += b >= MiB; return n; };
    if(part == "keep"){
        // (55 and 62 MiB: more than CPPTIFF_GPU_KEEP_MB lets a part stage on its way to the GPU, 48 MiB, so that each is one of its own, and less
        // than the CPU's way takes at once. Their pinned buffers, a quarter bigger, are above the 64 MiB that a slot keeps)
        const Strips a = stripFile("gpushortkeep0", COMPRESSION_PACKBITS, {55}, false), b = stripFile("gpushortkeep1", COMPRESSION_PACKBITS, {62}, false),
                     c = stripFile("gpushortkeep2", COMPRESSION_PACKBITS, {55}, false), d = stripFile("gpushortkeep3", COMPRESSION_LZW, {20, 20}, false);
        const std::vector<const Strips*> files{&a, &b, &c, &d};
        Ptr out = 0, block = 0;
        output(out, 212*MiB);
        output(block, 512*MiB);
        std::string kept[2], wrong;
        for(const bool lends : {false, true}){
            setFree(24*MiB);
            GpuTiffScratch asks, fills;
            asks.askShort = true;
            bool ok = readStrips(files, out, lends ? &asks : nullptr);
            if(lends && !asks.isShort) wrong += " not told that it is short";
            else if(lends){
                fills.base = (void*)(uintptr_t)block;
                fills.bytes = std::min<uint64_t>(512*MiB, asks.needed);
                fills.nothingCached = fills.fillBlock = true;
                ok = readStrips(files, out, &fills);
            }
            if(!ok) wrong += std::string(lends ? " in a block: " : " alone: ") + e.substr(0, 200);
            kept[lends] = pinnedNow();
            for(int i = 0; const uint64_t n = pinnedSize(i); i++) if(n > 64*MiB) wrong += std::string(lends ? " after the block" : " alone") + " a pinned buffer of " + std::to_string(n >> 20) + " MiB kept";
        }
        check(wrong.empty() && kept[0] == kept[1], "R20 strips that only the CPU decodes, CPPTIFF_GPU_KEEP_MB=128: pinned after a short read " + kept[0] + ", after one in a block " + kept[1] + (wrong.empty() ? "" : ". WRONG" + wrong));
        // (a strip of 120 MiB, whose pinned buffer of 150 is too big to be kept, and one of 70, whose own, of 87, could be. The read before leaves
        // two of 85 MiB, one of which the smaller strip then goes through: what is kept after this one follows what the read made as it was found short, none, not its smaller strip's part)
        const Strips f = stripFile("gpushortkeep4", COMPRESSION_PACKBITS, {68, 68}, false), g = stripFile("gpushortkeep5", COMPRESSION_PACKBITS, {120}, false),
                     h = stripFile("gpushortkeep6", COMPRESSION_PACKBITS, {70}, false);
        const std::vector<const Strips*> both{&g, &h};
        wrong.clear();
        std::string first[2];
        for(const bool lends : {false, true}){
            setFree(ease);
            gpuReleaseTiffBuffers();
            setFree(24*MiB);
            if(!readStrips({&f}, out, nullptr)) wrong += " the read before: " + e.substr(0, 200);
            first[lends] = pinnedNow();
            int big = 0;
            for(int i = 0; const uint64_t n = pinnedSize(i); i++) big += n > 64*MiB;
            if(big != 2) wrong += " " + std::to_string(big) + " big buffers before it";
            setFree(150*MiB);
            GpuTiffScratch asks, fills;
            asks.askShort = true;
            bool ok = readStrips(both, out, lends ? &asks : nullptr, true);
            if(lends && !asks.isShort) wrong += " not told that it is short";
            else if(lends){
                fills.base = (void*)(uintptr_t)block;
                fills.bytes = std::min<uint64_t>(512*MiB, asks.needed);
                fills.nothingCached = fills.fillBlock = true;
                ok = readStrips(both, out, &fills, true);
            }
            if(!ok) wrong += std::string(lends ? " in a block: " : " alone: ") + e.substr(0, 200);
            kept[lends] = pinnedNow();
            for(int i = 0; const uint64_t n = pinnedSize(i); i++) if(n > 64*MiB) wrong += std::string(lends ? " after the block" : " alone") + " a pinned buffer of " + std::to_string(n >> 20) + " MiB kept";
        }
        check(wrong.empty() && kept[0] == kept[1], "R24 a strip too big for CPPTIFF_GPU_KEEP_MB=128 and a smaller one, MATLAB's layout: pinned before " + first[0] + ", after a short read " + kept[0] + ", after one in a block " + kept[1] +
              (wrong.empty() ? "" : ". WRONG" + wrong));
        // (reads that make their pinned buffers anew each time, each bigger than is kept, but whose GPU buffers were kept)
        const auto asked = (long(*)())fn("fake_queries");
        const auto tables = (void(*)(uint64_t))fn("fake_tables");
        const std::vector<const Strips*> two{&a, &b}, one{&g};
        struct Read { const char* what; const std::vector<const Strips*> &files; long mb; bool asks; };
        for(const bool tells : {false, true}){
            wrong.clear();
            std::string seen;
            setFree(ease);
            gpuReleaseTiffBuffers();
            // (a page of the GPU's for each 32 MiB pinned, so that the free memory last heard of is too high by some)
            tables(32*MiB);
            for(const Read &r : {Read{"the first", two, 6144, true}, Read{"the next", two, -1, false}, Read{"all other memory taken since", two, 0, false}, Read{"again", two, -1, false},
                                 Read{"a bigger strip, 40 MiB free", one, 40, true}, Read{"memory given back", two, 6144, true}, Read{"the last", two, -1, false}}){
                if(r.mb >= 0) setFree((uint64_t)r.mb*MiB);
                asked(); made(); refused();
                GpuTiffScratch asks;
                asks.askShort = true;
                bool ok = readStrips(r.files, out, tells ? &asks : nullptr);
                if(tells && !ok && asks.isShort) ok = readStrips(r.files, out, nullptr);
                const long questions = asked(), buffersMade = made(), no = refused();
                seen += (seen.empty() ? "" : ", ") + std::string(r.what) + " " + std::to_string(questions);
                if(!ok) wrong += std::string(" ") + r.what + ": " + e.substr(0, 200);
                if((questions > 0) != r.asks) wrong += std::string(" ") + r.what + (r.asks ? ": did not ask" : ": asked");
                if(no || (!r.asks && buffersMade)) wrong += std::string(" ") + r.what + ": " + std::to_string(no) + " GPU buffers refused, " + std::to_string(buffersMade) + " made";
                for(int i = 0; const uint64_t n = pinnedSize(i); i++) if(n > 64*MiB) wrong += std::string(" ") + r.what + ": a pinned buffer of " + std::to_string(n >> 20) + " MiB kept";
            }
            tables(0);
            check(wrong.empty(), std::string("R25 reads that pin their buffers anew") + (tells ? ", told where they are short" : "") + ", questions for the free memory: " + seen + (wrong.empty() ? "" : ". WRONG" + wrong));
        }
        for(const Strips* q : {&f, &g, &h}) unlink(q->path.c_str());
        for(const Strips* q : files) unlink(q->path.c_str());
        check(toldShort > 0, "reads were told that they are short of memory: " + std::to_string(toldShort.load()));
        std::printf("%d of %d GPU shortage checks passed\n", total_ - failures, total_);
        return failures ? 1 : 0;
    }
    if(part == "clock"){
        // (R26: the GPU stopped before the call. devalloc refuses one buffer of each reservation, the ones before it made: those are what the call then
        // frees. The second read finds too little by itself. A write that the GPU does not compress fails for that where the GPU goes on, too)
        const auto waits = (long(*)())fn("fake_waits");
        const Strips f = stripFile("gpushortstop", COMPRESSION_LZW, {4, 4, 4, 4}, true), g = stripFile("gpushortstopnone", COMPRESSION_NONE, std::vector<int>(12, 1), true);
        Ptr out = 0;
        output(out, 32*MiB);
        // (thrown away: a process's first read starts nvCOMP)
        readStrips({&g}, out, nullptr);
        const std::string w = dir + "/gpushortstopw.tif";
        auto write = [&](const char* codec, void* stream){
            e.clear();
            return gpuWriteTiff(w.c_str(), (void*)(uintptr_t)out, 1024, 512, 16, 16, 1, 1, codec, "w", true, 0, stream, 2, e) == 0;
        };
        struct Case { const char* what; const char* hook; const char* codec; const Strips* file; uint64_t mb; const char* most; };
        for(const Case &c : {Case{"a read", "devalloc:2", nullptr, &f, 1024, nullptr}, Case{"a read with 6 MiB free", "", nullptr, &g, 6, "2"},
                             Case{"a write", "devalloc:3", "none", nullptr, 1024, nullptr}, Case{"an LZW write", "devalloc:3", "lzw", nullptr, 1024, nullptr},
                             Case{"a zstd write", "devalloc:2", "zstd", nullptr, 1024, nullptr}}){
            bool done[2] = {false, false}, next = false;
            double took[2] = {0, 0};
            long waited[2] = {0, 0};
            int aside[2] = {0, 0};
            std::string text;
            alarm(120);
            for(const int stops : {0, 1}){
                setFree(ease);
                gpuReleaseTiffBuffers();
                setFree(c.mb*MiB);
                who(c.hook);
                if(c.most) setenv("CPPTIFF_GPU_PART_MAX_MB", c.most, 1);
                waits();
                if(stops){ setenv("CPPTIFF_GPU_TIMEOUT", "1", 1); hang(1); }
                const auto t0 = std::chrono::steady_clock::now();
                done[stops] = c.codec ? write(c.codec, nullptr) : readStrips({c.file}, out, nullptr);
                took[stops] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                text = e;
                waited[stops] = waits();
                aside[stops] = gpuTiffSetAsideOn(0);
                hang(0);
                unsetenv("CPPTIFF_GPU_TIMEOUT");
                unsetenv("CPPTIFF_GPU_PART_MAX_MB");
                who("");
            }
            setFree(ease);
            next = c.codec ? write(c.codec, nullptr) : readStrips({c.file}, out, nullptr);
            const std::string after = e;
            const bool timedOut = text.find("within CPPTIFF_GPU_TIMEOUT") != std::string::npos;
            char line[160];
            std::snprintf(line, sizeof line, "%s after %.1f s where it goes on, %s after %.1f s where not", done[0] ? "right" : "an error", took[0], done[1] ? "NO ERROR" : "an error", took[1]);
            const bool fails = c.codec && c.codec[0] != 'z';
            check(done[0] != fails && !done[1] && timedOut && took[1] < took[0] + 1.9 && !waited[0] && !waited[1] && !aside[0] && aside[1] == 1 && next,
                  std::string("R26 ") + c.what + " short of a buffer on a GPU that has stopped, a time limit of 1 s: " + line + ", " + std::to_string(waited[1]) + " frees behind it, set aside " +
                  std::to_string(aside[1]) + (timedOut || done[1] ? "" : ", ANOTHER ERROR: " + text.substr(0, 200)) + (next ? ", the next call right" : ", the next call: " + after.substr(0, 200)));
        }
        // (the caller's work before the call goes on for 2 s, the limit is 1)
        for(const bool writes : {false, true}){
            setFree(ease);
            gpuReleaseTiffBuffers();
            setFree(1024*MiB);
            who("devalloc:2");
            setenv("CPPTIFF_GPU_TIMEOUT", "1", 1);
            waits();
            only(callers);
            hang(1);
            std::vector<GpuTiffRead> reads{GpuTiffRead{f.path, {}, (void*)(uintptr_t)out}};
            if(wipe(out, 1, 16, callers)) e = "no work queued";
            std::atomic<bool> gone{false};
            std::thread t([&]{ std::this_thread::sleep_for(std::chrono::seconds(2)); gone = true; hang(0); });
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = writes ? write("zstd", callers) : askedRead(reads, false, callers, 2, e) == 0;
            const bool waited = gone;
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            t.join();
            only(nullptr);
            unsetenv("CPPTIFF_GPU_TIMEOUT");
            who("");
            check(ok && waited && !waits(), std::string("R26 ") + (writes ? "a write" : "a read") + " behind 2 s of its caller's work, a time limit of 1 s: " + (ok ? "right" : e.substr(0, 200)) + ", " + std::to_string(took).substr(0, 3) + " s");
        }
        // (nothing free, so that not even the first buffer is made, and the slots without any: nothing to free. The look is all there is, and the call after
        // this one, of the other kind, is not to wait for it, nor gpuReleaseTiffBuffers, which would free pinned memory)
        const auto since = [](const std::chrono::steady_clock::time_point t){ return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
        for(const bool writes : {false, true}){
            setFree(ease);
            gpuReleaseTiffBuffers();
            setFree(0);
            const bool first = readStrips({&f}, out, nullptr);
            const uint64_t kept = pinnedHeld();
            setenv("CPPTIFF_GPU_STRICT", "1", 1);
            setenv("CPPTIFF_GPU_TIMEOUT", "1", 1);
            hang(1);
            const auto t0 = std::chrono::steady_clock::now();
            const bool strict = writes ? write("none", nullptr) : readStrips({&f}, out, nullptr);
            const double took = since(t0);
            const std::string text = e;
            const int aside = gpuTiffSetAsideOn(0);
            const auto t1 = std::chrono::steady_clock::now();
            const bool other = writes ? readStrips({&f}, out, nullptr) : write("none", nullptr);
            const std::string after = e;
            gpuReleaseTiffBuffers();
            const double tookAfter = since(t1);
            const long waited = waits();
            hang(0);
            unsetenv("CPPTIFF_GPU_TIMEOUT");
            setenv("CPPTIFF_GPU_STRICT", "0", 1);
            gpuReleaseTiffBuffers();
            const uint64_t left = pinnedHeld();
            setFree(ease);
            const bool next = readStrips({&f}, out, nullptr);
            check(first && kept > MiB && !strict && text.find("within CPPTIFF_GPU_TIMEOUT") != std::string::npos && text.find("Not enough GPU memory") != std::string::npos && took > 0.9 && took < 1.9 && aside == 1 &&
                  !other && after.find("still running the work of an earlier call") != std::string::npos && tookAfter < 0.5 && !waited && left < MiB && next,
                  std::string("R26 a ") + (writes ? "write" : "strict read") + " with nothing to free on a GPU that has stopped, a time limit of 1 s: an error after " + std::to_string(took).substr(0, 3) + " s, set aside " + std::to_string(aside) +
                  ", the next call and gpuReleaseTiffBuffers " + (other ? "WORKED" : "refused") + " after " + std::to_string(tookAfter).substr(0, 3) + " s, " + std::to_string(waited) + " waits behind it, pinned " + std::to_string(kept >> 20) + ", then " +
                  std::to_string(left >> 20) + " MiB once it goes on" + (next ? "" : ", the next read: " + e.substr(0, 200)) + (text.find("within CPPTIFF_GPU_TIMEOUT") != std::string::npos ? "" : ", ANOTHER ERROR: " + text.substr(0, 200)));
        }
        // (nor does such a call wait for the caller's work before it, which goes on without end here)
        for(const bool writes : {false, true}){
            setFree(ease);
            gpuReleaseTiffBuffers();
            setFree(0);
            const bool first = readStrips({&f}, out, nullptr);
            setenv("CPPTIFF_GPU_STRICT", "1", 1);
            setenv("CPPTIFF_GPU_TIMEOUT", "1", 1);
            waits();
            only(callers);
            hang(1);
            wipe(out, 1, 16, callers);
            std::atomic<bool> back{false};
            std::thread t([&]{ for(int i = 0; i < 200 && !back; i++) std::this_thread::sleep_for(std::chrono::milliseconds(50)); hang(0); });
            const auto t0 = std::chrono::steady_clock::now();
            const bool strict = writes ? write("none", callers) : !askedRead({GpuTiffRead{f.path, {}, (void*)(uintptr_t)out}}, false, callers, 2, e);
            const double took = since(t0);
            const std::string text = e;
            const int aside = gpuTiffSetAsideOn(0);
            back = true;
            t.join();
            only(nullptr);
            unsetenv("CPPTIFF_GPU_TIMEOUT");
            setenv("CPPTIFF_GPU_STRICT", "0", 1);
            setFree(ease);
            const bool next = readStrips({&f}, out, nullptr);
            check(first && !strict && text.find("Not enough GPU memory") != std::string::npos && text.find("its work may still") == std::string::npos && took < 0.9 && !aside && !waits() && next,
                  std::string("R26 a ") + (writes ? "write" : "strict read") + " with nothing to free behind its caller's work, which never ends: " + (strict ? "NO ERROR" : "an error") + " after " + std::to_string(took).substr(0, 4) + " s, set aside " +
                  std::to_string(aside) + (text.find("Not enough GPU memory") != std::string::npos ? "" : ", ANOTHER ERROR: " + text.substr(0, 200)) + (next ? "" : ", the next read: " + e.substr(0, 200)));
        }
        // (nvCOMP's start on a GPU that has stopped: nvCOMP waits in there for the context's GPU work, with no limit, so the library waits for it before, with
        // one, whatever is free. A new context, its kernels loaded by a read before. With 130 MiB free, more than the start as counted in full, no module is
        // loaded for it: nvCOMP finds there the memory that the module would take)
        const auto reset = (void(*)())fn("fake_reset");
        const auto modules = (long(*)())fn("fake_modules"), asked = (long(*)())fn("fake_queries");
        long loaded[2] = {0, 0}, waited = 0;
        bool done[2] = {false, false}, warm = true;
        double took[2] = {0, 0};
        std::string text;
        auto start = [&](const Strips &n, const uint64_t free, const int stops){
            modules();
            waits();
            setFree(free);
            if(stops){ setenv("CPPTIFF_GPU_TIMEOUT", "1", 1); hang(1); }
            const auto t0 = std::chrono::steady_clock::now();
            done[stops] = readStrips({&n}, out, nullptr);
            took[stops] = since(t0);
            text = e;
            loaded[stops] = modules();
            waited += waits();
            hang(0);
            unsetenv("CPPTIFF_GPU_TIMEOUT");
        };
        auto stopped = [&](const Strips &n, const uint64_t free, const int module){
            setFree(ease);
            const bool next = readStrips({&n}, out, nullptr);
            check(warm && done[0] && loaded[0] == module && !done[1] && !loaded[1] && !waited && took[1] < took[0] + 1.9 && text.find("within CPPTIFF_GPU_TIMEOUT") != std::string::npos && next,
                  "R26 nvCOMP's start on a GPU that has stopped, a time limit of 1 s, " + std::to_string(free/MiB) + " MiB free: " + std::to_string(loaded[0]) + " module loaded where it goes on, " + std::to_string(loaded[1]) + " where not, " + (done[1] ? "NO ERROR" : "an error") + " after " +
                  std::to_string(took[1]).substr(0, 3) + " s" + (next ? "" : ", the next read: " + e.substr(0, 200)) + (text.find("within CPPTIFF_GPU_TIMEOUT") != std::string::npos ? "" : ", ANOTHER ERROR: " + text.substr(0, 200)));
        };
        const Strips four = stripFile("gpushortstopz", COMPRESSION_ZSTD, {4, 4, 4, 4}, true);
        for(const int stops : {0, 1}){
            reset();
            output(out, 32*MiB);
            warm = readStrips({&f}, out, nullptr) && warm;
            who("shortread:0");
            start(four, 130*MiB, stops);
            who("");
        }
        stopped(four, 130*MiB, 0);
        // (and with so little that the library loads a module for the start, right behind a look. A read that goes whole, of more strips than its two
        // threads decode as soon as the GPU, with room beside it for the smaller count of the start and not for the one in full: the most free memory, in
        // steps of 4 MiB, with which it loads that module. Only where the driver loads modules as they are used, and with nothing held by the library, whose
        // buffers would hold the whole read)
        const auto lazy = (void(*)(int))fn("fake_lazy");
        lazy(1);
        const Strips n = stripFile("gpushortstopy", COMPRESSION_ZSTD, std::vector<int>(32, 1), true);
        auto scarcely = [&](const uint64_t free, const int stops){
            reset();
            output(out, 32*MiB);
            warm = readStrips({&f}, out, nullptr) && warm;
            gpuReleaseTiffBuffers();
            start(n, free, stops);
        };
        uint64_t scarce = 260*MiB;
        waited = 0;
        do scarcely(scarce -= 4*MiB, 0); while(!loaded[0] && scarce > 60*MiB);
        scarcely(scarce, 1);
        stopped(n, scarce, 1);
        // (R29. most: the most free memory, in steps of 4 MiB, with which a read of 36 strips starts nvCOMP by the smaller count and one of two strips, of as
        // many bytes, then goes by the CPU, as where nvCOMP has not started: both are too small for the GPU in parts. less: strips that the CPU decodes slower
        // than the GPU, of so few bytes that the count in full would have started nvCOMP with them. fake_decodes: nvCOMP's calls. 42 MiB: what a start takes
        // with these multiprocessors)
        void* const nvLib = dlopen(std::getenv("CPPTIFF_NVCOMP_LIBRARY") ? std::getenv("CPPTIFF_NVCOMP_LIBRARY") : "", RTLD_NOW | RTLD_NOLOAD);
        const auto decodes = nvLib ? (long(*)())dlsym(nvLib, "fake_decodes") : nullptr;
        const auto starts = nvLib ? (void(*)(size_t))dlsym(nvLib, "fake_start") : nullptr;
        const auto streamPage = (void(*)(int))fn("fake_streampage");
        const size_t quarter = 256 << 10;
        const Strips big = stripFile("gpushortmark0", COMPRESSION_ZSTD, std::vector<int>(36, 3), true, quarter), less = stripFile("gpushortmark1", COMPRESSION_ZSTD, std::vector<int>(30, 2), true, quarter),
                     few = stripFile("gpushortmark2", COMPRESSION_ZSTD, {54, 54}, true, quarter), many = stripFile("gpushortmark3", COMPRESSION_ZSTD, std::vector<int>(40, 1), true);
        std::string failed;
        // (a new context, its first reads: which of them nvCOMP decoded, G, and which the CPU, C)
        auto ways = [&](const uint64_t free, const std::vector<const Strips*> &files, const bool page, const bool first = false, const uint64_t outBytes = (uint64_t)40 << 20){
            std::string by;
            reset();
            output(out, outBytes);
            // (first: the context's first reads. Else its kernels are loaded, and nothing is held)
            if(!first && !readStrips({&f}, out, nullptr)) failed += " the read before";
            gpuReleaseTiffBuffers();
            setFree(free);
            streamPage(page);
            modules();
            for(const Strips* q : files){
                decodes();
                if(!readStrips({q}, out, nullptr)) failed += " " + std::to_string(free/MiB) + " MiB: " + e.substr(0, 150);
                by += decodes() ? 'G' : 'C';
            }
            streamPage(0);
            return by;
        };
        if(!decodes || !starts || !streamPage) failed = " the stand-in is not the one expected";
        else{
            uint64_t most = 400*MiB;
            starts(42*MiB);
            do most -= 4*MiB; while(ways(most, {&big, &few}, false) != "GC" && most > 100*MiB);
            const std::string kept = ways(most, {&big, &few, &big, &few}, false), gone = ways(most, {&big, &less, &few, &big}, false);
            check(failed.empty() && kept == "GCGC" && gone == "GGGG", "R29 " + std::to_string(most/MiB) + " MiB free: 36 strips start nvCOMP by the smaller count, then two strips: " + kept +
                  " (GCGC), with 30 strips read between them: " + gone + " (GGGG)" + failed);
            // (R33. After such a start, with 14, 40 and 60 MiB free since: reads that the CPU decodes sooner, one of strips that are only copied and one of tiles, which the
            // kernels place, each with a GpuTiffScratch and no block. It is told what the GPU's way takes, and not that nvCOMP's start was short, and the same
            // read then goes to nvCOMP in a block of just that size. With nvCOMP not started the first is told that its start was short, and the first of tiles, whose strips the
            // CPU decodes and the GPU places, says so on stderr, once a process: none of those after a start does)
            failed.clear();
            std::string tells;
            int notes[2] = {0, 0};
            Ptr block = 0;
            auto told = [&](const Strips &q, const bool started, const bool keep, const uint64_t left){
                reset();
                output(out, 40*MiB);
                output(block, 300*MiB);
                if(!readStrips({&f}, out, nullptr)) failed += " the read before";
                gpuReleaseTiffBuffers();
                setFree(most);
                decodes();
                if(started && (!readStrips({&big}, out, nullptr) || !decodes())) failed += " nvCOMP did not start";
                gpuReleaseTiffBuffers();
                setFree(left);
                GpuTiffScratch s, b;
                s.nothingCached = b.nothingCached = true;
                s.keep = b.keep = keep;
                bool ok = false;
                notes[started] += said("cpp-tiff: a GPU read decoded its zstd strips on the CPU, since GPU memory is too short for nvCOMP's start", [&]{ ok = readStrips({&q}, out, &s); });
                ok = ok && !decodes() && s.startShort == !started && s.needed > 0;
                tells += " | " + std::to_string(s.needed/MiB) + " MiB" + (s.startShort ? ", its start short" : "") + (ok ? "" : " (WRONG: " + e.substr(0, 150) + ")");
                if(!started || !s.needed) return ok;
                b.base = (void*)(uintptr_t)block;
                b.bytes = s.needed;
                const bool lent = readStrips({&q}, out, &b) && decodes() && b.used > 0 && b.used <= s.needed && b.needed <= s.needed;
                tells += ", in a block of that " + (lent ? std::string("right") : "WRONG: " + (e.empty() ? std::to_string(b.used/MiB) + " MiB used, " + std::to_string(b.needed/MiB) + " needed" : e.substr(0, 150)));
                return ok && lent;
            };
            const Strips tiled = tileFile("gpushortmark6", 2);
            bool all = true;
            for(const bool keep : {true, false}){
                for(const int left : {14, 40, 60}) for(const Strips* q : {&few, &tiled}) all = told(*q, true, keep, left*MiB) && all;
                for(const Strips* q : {&few, &tiled}) all = told(*q, false, keep, 14*MiB) && all;
            }
            unlink(tiled.path.c_str());
            check(all && notes[true] == 0 && notes[false] == 1 && failed.empty(), "R33 reads with a GpuTiffScratch and no block after a start by the smaller count, 14, 40 and 60 MiB free, and with nvCOMP not started (strips, tiles each), kept and not; said on stderr that its start was short " +
                  std::to_string(notes[true]) + " (0) and " + std::to_string(notes[false]) + " times (1)" + tells + failed);
            // (R34. One call that starts both decompressors by the smaller count, of zstd and deflate strips: two deflate strips then go by the CPU too. both: the most
            // free memory, in steps of 4 MiB, with which it does. then: 4 MiB less than the most with which the two go by the CPU where nvCOMP has not started, as the
            // mark counts 2 MiB less than that start. 20 MiB for each start, both of which the smaller count then holds. alone: the same as both, for a call of the deflate strips
            // alone, whose start takes 2 MiB, and two smaller strips after it, 40 MiB free)
            failed.clear();
            const Strips flats = stripFile("gpushortmark7", COMPRESSION_ADOBE_DEFLATE, std::vector<int>(52, 1), true, quarter), flat2 = stripFile("gpushortmark8", COMPRESSION_ADOBE_DEFLATE, {40, 40}, true, quarter), flat3 = stripFile("gpushortmark9", COMPRESSION_ADOBE_DEFLATE, {20, 20}, true, quarter);
            auto after = [&](const uint64_t free, const uint64_t then, const std::vector<const Strips*> &start, const std::vector<const Strips*> &next){
                std::string by;
                reset();
                output(out, 40*MiB);
                if(!readStrips({&f}, out, nullptr)) failed += " the read before";
                gpuReleaseTiffBuffers();
                setFree(free);
                decodes();
                if(!start.empty()){
                    if(!readStrips(start, out, nullptr)) failed += " " + std::to_string(free/MiB) + " MiB: " + e.substr(0, 150);
                    by += decodes() ? 'G' : 'C';
                    gpuReleaseTiffBuffers();
                }
                for(const Strips* q : next){
                    setFree(then);
                    if(!readStrips({q}, out, nullptr)) failed += " " + std::to_string(then/MiB) + " MiB then: " + e.substr(0, 150);
                    by += decodes() ? 'G' : 'C';
                    gpuReleaseTiffBuffers();
                }
                return by;
            };
            uint64_t both = 400*MiB, alone = 400*MiB, then = 200*MiB;
            const std::vector<const Strips*> two = {&big, &flats}, one = {&flats}, each = {&flat2, &few}, smaller = {&flat3};
            starts(20*MiB);
            while(after(0, then, {}, each)[0] != 'C' && then > 20*MiB) then -= 2*MiB;
            then -= 4*MiB;
            do both -= 4*MiB; while(after(both, then, two, each).substr(0, 2) != "GC" && both > 100*MiB);
            const std::string marked = after(both, then, two, each), beside = after(both + 200*MiB, then, two, each);
            starts(2*MiB);
            do alone -= 4*MiB; while(after(alone, 40*MiB, one, smaller) != "GC" && alone > 40*MiB);
            const std::string flat = after(alone + 200*MiB, 40*MiB, one, smaller);
            starts(42*MiB);
            for(const Strips* q : {&flats, &flat2, &flat3}) unlink(q->path.c_str());
            check(failed.empty() && then > 20*MiB && both > 100*MiB && marked == "GCC" && beside.substr(0, 2) == "GG" && alone > 40*MiB && flat == "GG", "R34 " + std::to_string(both/MiB) + " MiB free: zstd and deflate strips in one call start nvCOMP by the smaller count, then with " +
                  std::to_string(then/MiB) + " MiB two deflate strips and two of zstd: " + marked + " (GCC), after a start with 200 MiB more: " + beside + " (GG); deflate alone so with " +
                  std::to_string(alone/MiB) + " MiB free, the next with 40 by the CPU, with 200 more at the start: " + flat + " (GG)" + failed);
            // (R35. edge: the least free memory, in steps of 1 MiB, with which three such reads of 36 strips go to nvCOMP by the smaller count, the first the context's first.
            // With a page for its stream they go by the CPU. looks: their questions for the free memory, the first's more or fewer)
            failed.clear();
            std::string looks;
            auto three = [&](const uint64_t free, const bool page){
                std::string by;
                reset();
                output(out, 40*MiB);
                setFree(free);
                streamPage(page);
                modules();
                looks.clear();
                for(int i = 0; i < 3; i++){
                    GpuTiffScratch s;
                    s.keep = s.nothingCached = true;
                    asked();
                    decodes();
                    if(!readStrips({&big}, out, &s)) failed += " " + std::to_string(free/MiB) + " MiB: " + e.substr(0, 150);
                    by += decodes() ? 'G' : 'C';
                    if(i) looks += (looks.empty() ? "" : ", ") + std::to_string(asked());
                }
                streamPage(0);
                return by;
            };
            uint64_t edge = 40*MiB;
            while(three(edge, false) != "GGG" && edge < 200*MiB) edge += MiB;
            const std::string paged = three(edge, true);
            check(failed.empty() && edge < 200*MiB && paged == "CCC" && looks == "1, 0", "R35 three reads with a GpuTiffScratch and no block, nvCOMP not started, " + std::to_string(edge/MiB) + " MiB free, of which the first's stream takes a page: " + paged +
                  " (CCC), looks at the free memory of the second and third " + looks + " (1, 0)" + failed);
            // (R36. A zstd and a deflate file in one call on one thread, four times, the first the context's first, by steps of 512 KiB around where the first makes buffers that the last of them
            // finds no room beside, nvCOMP's start behind it: the reads with a GpuTiffScratch and no block go the same way as those with none, all to nvCOMP with 201.5
            // and 202 MiB free)
            failed.clear();
            const Strips flat4 = stripFile("gpushortmark10", COMPRESSION_ADOBE_DEFLATE, std::vector<int>(48, 2), true, quarter);
            auto heal = [&](const uint64_t free, const bool scratch){
                std::string by;
                reset();
                output(out, 120*MiB);
                setFree(free);
                for(int i = 0; i < 4; i++){
                    GpuTiffScratch s;
                    s.keep = s.nothingCached = true;
                    decodes();
                    if(!readStrips({&few, &flat4}, out, scratch ? &s : nullptr, false, 1)) failed += " " + std::to_string(free/1024) + " KiB: " + e.substr(0, 150);
                    by += decodes() ? 'G' : 'C';
                }
                return by;
            };
            std::string otherWay, healed;
            for(uint64_t free = 198*MiB; free <= 206*MiB; free += MiB/2){
                const std::string none = heal(free, false), with = heal(free, true);
                if(none != with) otherWay += " " + std::to_string(free/1024) + " KiB: " + with + " (" + none + ")";
                if(free == 403*MiB/2 || free == 202*MiB) healed += (healed.empty() ? "" : ", ") + with;
            }
            unlink(flat4.path.c_str());
            check(failed.empty() && otherWay.empty() && healed == "GGGG, GGGG", "R36 zstd and deflate files in one call, four times with a GpuTiffScratch and no block, 198 to 206 MiB free: with 201.5 and 202 " + healed +
                  " (GGGG, GGGG)" + (otherWay.empty() ? "" : "; ANOTHER WAY THAN WITH NONE:" + otherWay) + failed);
            // (R30. least: the least with which that read goes to nvCOMP in parts beside the count in full, its stream taking nothing. With a page for the
            // stream the start finds less than was planned, and the read goes on in smaller parts)
            failed.clear();
            starts(0);
            uint64_t least = 60*MiB;
            while(ways(least, {&many}, false, true) != "G" && least < 400*MiB) least += 2*MiB;
            const std::string page = ways(least, {&many}, true, true), under = ways(least - 4*MiB, {&many}, true, true);
            check(failed.empty() && least < 400*MiB && page == "G" && under == "C", "R30 40 strips go to nvCOMP in parts from " + std::to_string(least/MiB) + " MiB free on, where the stream takes a page of it: " + page +
                  " (G), with 4 MiB less " + under + " (C)" + failed);
            // (R32. deflate strips, which go whole or not at all: where the stream's page leaves less than was planned with, which the whole pages that the
            // read's buffers are counted in still hold. enough: the least with which nvCOMP decodes them, the stream taking nothing. 8 strips of noise
            // with a MiB more than that; and 64 that get small, for which two parts are planned first, and one then, as that much free holds it)
            for(const int n : {8, 64}){
                failed.clear();
                const Strips flat = stripFile("gpushortmark5", COMPRESSION_ADOBE_DEFLATE, std::vector<int>(n, 1), n == 8);
                auto goes = [&](const uint64_t free, const bool page){ return ways(free, {&flat}, page, true, 72*MiB); };
                uint64_t enough = n*MiB;
                while(goes(enough, false) != "G" && enough < 200*MiB) enough += 8*MiB;
                while(goes(enough - MiB, false) == "G") enough -= MiB;
                const std::string whole = (n == 8 ? "" : goes(enough, true)) + goes(enough + MiB, true);
                unlink(flat.path.c_str());
                check(failed.empty() && enough < 200*MiB && whole == (n == 8 ? "G" : "GG"), "R32 " + std::to_string(n) + " deflate strips go to nvCOMP from " + std::to_string(enough/MiB) + " MiB free on, " +
                      (n == 8 ? "with 1 MiB more too" : "and just so") + " where the stream takes a page: " + whole + (n == 8 ? " (G)" : " (GG)") + failed);
            }
        }
        for(const Strips* q : {&big, &less, &few, &many}) unlink(q->path.c_str());
        lazy(0);
        for(const Strips* q : {&four, &n}) unlink(q->path.c_str());
        release(out);
        unlink(w.c_str());
        unlink(f.path.c_str());
        unlink(g.path.c_str());
        const long early = freedInUse();
        check(!early, "R14 no buffer let go in any read before the copies to it ended (" + std::to_string(early) + ")");
        std::printf("%d of %d GPU shortage checks passed\n", total_ - failures, total_);
        return failures ? 1 : 0;
    }
    const File big = stack("gpushortbig", 160, false, "zstd", 1);
    Ptr outBig = 0;
    output(outBig, big.v.size()*2);
    int lines = 0;
    // (the process's first read, nvCOMP not started: with no room for its start nor for the read)
    {
        setFree(6*MiB);
        const uint64_t before = used();
        bool right = false;
        lines = said("has no room for a read's buffers", [&]{ right = read(big, outBig, e); });
        check(right && used() <= before + 2*MiB, "R1 the first read of the process, 6 MiB free: " + (right ? "right" : "WRONG: " + e) + ", " + std::to_string((used() - before)/MiB) + " MiB held after");
        gpuReleaseTiffBuffers();
    }
    for(const char* codec : {"zstd", "none", "lzw"}) for(const bool flip : {false, true}){
        const File f = stack("gpushort", 96, flip, codec, 0);
        const std::string name = std::string(codec) + (flip ? ", MATLAB layout" : "");
        Ptr out = 0;
        output(out, f.v.size()*2);
        who("shortread:1");
        gpuReleaseTiffBuffers();
        setFree(ease);
        read(f, out, e);
        gpuReleaseTiffBuffers();
        const uint64_t bare = used();
        bool right = true, nothing = true, less = true;
        std::string held;
        for(const uint64_t mb : {60, 40, 24, 8, 0}) for(const bool kept : {false, true}){
            // (kept: the library holds the buffers of a read at ease of another file)
            setFree(ease);
            if(kept) right = read(big, outBig, e) && right;
            setFree(kept ? 0 : mb*MiB);
            refused(); made();
            const uint64_t before = used();
            const bool ok = read(f, out, e);
            const uint64_t top = peak(), after = used();
            if(!ok) std::printf("     %s at %llu MiB: %s\n", name.c_str(), (unsigned long long)mb, e.c_str());
            right = ok && right;
            nothing = !refused() && !made() && nothing;
            // (the kept buffers may hold the parts of this file: a read with room, which leaves them)
            less = top <= before && (after <= bare || (kept && after == before)) && less;
            if(!kept) held += " " + std::to_string((top - std::min(top, bare))/MiB) + "/" + std::to_string((after - std::min(after, bare))/MiB);
            gpuReleaseTiffBuffers();
        }
        check(right, "R1 " + name + ": right with 60 to 0 MiB free");
        check(nothing && less, "R2 " + name + ": no GPU buffer made or refused, none kept; MiB held while it ran/after:" + held);
        // (no room even for the smallest part, for a read whose parts the GPU decodes sooner)
        who("shortread:0");
        for(const uint64_t mb : {4, 0}){
            setFree(mb*MiB);
            lines += said("has no room for a read's buffers", [&]{ right = read(f, out, e); });
            check(right && used() <= bare, "R1 " + name + ", GPU parts asked for, " + std::to_string(mb) + " MiB free: " + (right ? "right" : "WRONG: " + e) + ", " + std::to_string((used() - bare)/MiB) + " MiB held after");
        }
        // (turned to the CPU halfway: with room for two parts, the memory gone once the read has n of its buffers, whatever the
        // driver reports. Which way it went, by its profile line: one that the buffers it has serve stays on the GPU. Both keep none)
        int cut = 0;
        bool back = true;
        right = true;
        std::string kept;
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        for(long n = 0; n <= 8; n++){
            gpuReleaseTiffBuffers();
            setFree(700*MiB);
            allow(n);
            refused();
            const bool turned = said("placed from pinned memory", [&]{ right = read(f, out, e) && right; });
            cut += turned;
            if((turned || refused()) && used() > bare){ back = false; kept += " " + std::to_string(n) + ":" + std::to_string((used() - bare)/MiB); }
        }
        unsetenv("CPPTIFF_GPU_PROFILE");
        gpuReleaseTiffBuffers();
        check(right && back && cut > 0, "R1 " + name + ", the memory gone once it has 0 to 8 buffers: " + std::to_string(cut) + " reads turned to the CPU, " + (right ? "right, " : "WRONG, ") +
              (back ? "nothing held after" : "MiB HELD after, by buffers made:" + kept));
        setFree(ease);
        refused(); made();
        right = read(f, out, e);
        check(right && made() > 0, "R4 " + name + ": the memory back, the next read has GPU buffers again");
        gpuReleaseTiffBuffers();
        if(codec[0] == 'z'){
            setFree(200*MiB);
            made();
            const bool onGpu = read(f, out, e) && made() > 0;
            gpuReleaseTiffBuffers();
            check(onGpu, "R3 " + name + ": with 200 MiB free the GPU keeps the parts it decodes sooner");
        }
        setenv("CPPTIFF_GPU_STRICT", "1", 1);
        who("");
        setFree(0);
        const bool failed = !read(f, out, e);
        check(failed && e.find("GPU: Not enough GPU memory for this read (") == 0 && used() <= bare, "R5 " + name + ", CPPTIFF_GPU_STRICT=1: " + e.substr(0, 90));
        setenv("CPPTIFF_GPU_STRICT", "0", 1);
        release(out);
        unlink(f.path.c_str());
    }
    check(lines == 1, "R1 the line for reads without room: said " + std::to_string(lines) + " times");
    release(outBig);
    unlink(big.path.c_str());
    // (two levels at which such a read failed: 40 MiB free, where its parts seem to fit but the driver hands out 2 MiB at a time, and 24)
    {
        const File f = stack("gpushort32", 32, false, "zstd", 0);
        Ptr out = 0;
        output(out, f.v.size()*2);
        for(const char* hook : {"", "shortread:0"}) for(int mb = 48; mb >= 16; mb -= 2){
            who(hook);
            gpuReleaseTiffBuffers();
            setFree((uint64_t)mb*MiB);
            if(!read(f, out, e)) check(false, "R1 zstd, 32 MiB, " + std::to_string(mb) + " MiB free, " + (*hook ? "GPU parts asked for: " : "as chosen: ") + e.substr(0, 200));
        }
        check(true, "R1 zstd, 32 MiB, 48 to 16 MiB free: read");
        gpuReleaseTiffBuffers();
        release(out);
        unlink(f.path.c_str());
    }
    {
        std::vector<File> files;
        for(int i = 0; i < 6; i++) files.push_back(stack("gpushort" + std::to_string(i), i < 3 ? 40 : 130, i % 2, i % 3 ? "zstd" : "none", i));
        std::vector<Ptr> out(3);
        for(Ptr &o : out) output(o, 130*MiB);
        std::mt19937 g(1);
        int wrong = 0, calls = 0;
        for(int i = 0; i < 40; i++){
            if(g() % 6 == 0) gpuReleaseTiffBuffers();
            who(g() % 2 ? "" : g() % 2 ? "shortread:1" : "shortread:0");
            const uint64_t frees[8] = {0, 20, 50, 80, 120, 200, 300, 900};
            setFree(frees[g() % 8]*MiB);
            const int n = g() % 4 ? 1 : 3;
            std::vector<std::thread> t;
            std::vector<std::string> bad(3);
            for(int j = 0; j < n; j++){
                const File* f = &files[g() % 6];
                t.emplace_back([&, f, j]{
                    setCtx(ctx);
                    std::string err;
                    if(!read(*f, out[(size_t)j], err)) bad[(size_t)j] = err.empty() ? "wrong values" : err;
                });
            }
            for(auto &q : t) q.join();
            for(const std::string &b : bad) if(!b.empty()){ wrong++; std::printf("     %s\n", b.c_str()); }
            calls += n;
        }
        check(!wrong, "R6 " + std::to_string(calls) + " reads of six files with changing free memory, down to none: " + std::to_string(wrong) + " failed");
        for(const File &f : files) unlink(f.path.c_str());
    }
    for(const char* codec : {"none", "zstd", "lzw"}) for(const uint64_t w : {301, 40001}) for(const bool flip : {false, true}){
        const uint64_t h = 700, z = 3;
        std::vector<uint8_t> v(w*h*z);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint8_t)(i%7*31 + (i >> 9));
        const std::string path = dir + "/gpushortrows.tif", log = dir + "/gpushortrows.txt";
        if(writeTiffParallelHelper(path.c_str(), v.data(), 8, "w", w, h, z, 0, flip, codec, 1, 0, 1)){ std::printf("FAIL no file\n"); return 1; }
        Ptr out = 0;
        output(out, v.size());
        std::memset((void*)out, 1, v.size());
        gpuReleaseTiffBuffers();
        who("shortread:3");
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        refused(); made();
        std::fflush(stderr);
        const int was = dup(2), to = open(log.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        dup2(to, 2);
        const bool right = askedRead({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, flip, nullptr, 2, e) == 0 && !std::memcmp((void*)out, v.data(), v.size());
        const long buffers = made();
        std::fflush(stderr);
        dup2(was, 2);
        close(was);
        close(to);
        unsetenv("CPPTIFF_GPU_PROFILE");
        who("");
        std::string text;
        if(FILE* q = std::fopen(log.c_str(), "r")){ char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, q))) text.append(b, n); std::fclose(q); }
        unlink(log.c_str());
        const size_t at = text.find("no GPU buffers (");
        int parts = 0, copied = -1, copies = -1;
        if(at != std::string::npos) std::sscanf(text.c_str() + at, "no GPU buffers (%d parts, %d by %d copies", &parts, &copied, &copies);
        check(right && !buffers && parts > 0 && copied == (flip ? 0 : parts) && copies == copied, std::string("R7 ") + codec + ", rows of " + std::to_string(w) + " bytes" + (flip ? ", MATLAB layout" : "") +
              ": " + (right ? "right" : "WRONG: " + e) + ", " + std::to_string(parts) + " parts, " + std::to_string(copied) + " by " + std::to_string(copies) + " copies, " + std::to_string(buffers) + " GPU buffers made");
        release(out);
        unlink(path.c_str());
    }
    for(const char* codec : {"none", "zstd", "lzw"}) for(const int kind : {0, 1, 2, 3}){
        const uint64_t spp = kind == 3 ? 3 : 1, z = 96/spp;
        std::vector<uint16_t> v(x*y*z*spp);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/3 + i%13)*2654435761u >> (20 + (i >> 24)%3));
        const std::string path = dir + "/gpushortkinds.tif";
        const bool flip = kind == 1 || kind == 3;
        if(writeTiffParallelHelper(path.c_str(), v.data(), 16, "w", x, y, z, 0, flip, codec, 1, kind == 2 ? 512 : 0, spp)){ std::printf("FAIL no file\n"); return 1; }
        Ptr out = 0;
        output(out, v.size()*2);
        auto read = [&]{
            std::memset((void*)out, 1, v.size()*2);
            return askedRead({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, flip, nullptr, 2, e) == 0 && !std::memcmp((void*)out, v.data(), v.size()*2);
        };
        // (LZW's parts are the GPU's to decode, whatever their layout)
        const bool copied = (kind == 0 && codec[0] != 'l') || (kind == 1 && codec[0] == 'z');
        std::string seen;
        bool right = true, as = true;
        for(const uint64_t mb : {60, 2}){
            setFree(ease);
            gpuReleaseTiffBuffers();
            const uint64_t before = used();
            setFree(mb*MiB);
            made();
            right = read() && right;
            const long m = made();
            as = as && (m > 0) == (mb == 60 && !copied) && used() == before;
            seen += (seen.empty() ? "" : ", ") + std::to_string(m) + " GPU buffers with " + std::to_string(mb) + " MiB free (" + std::to_string((used() - before)/MiB) + " MiB kept)";
        }
        check(right && as, std::string("R8 ") + codec + (kind == 3 ? ", RGB, MATLAB layout" : kind == 1 ? ", MATLAB layout" : kind == 2 ? ", narrow tiles" : "") + ": " + (right ? "right, " : "WRONG: " + e + ", ") + seen);
        release(out);
        unlink(path.c_str());
    }
    {
        struct Kind { const char* what; int bits; uint64_t x, y, z, spp; uint32_t rows, tile; bool planar, bigEndian; int predictor; };
        const std::vector<Kind> kinds{{"8-bit odd rows", 8, 1001, 701, 3, 1, 701, 0, false, false, 1}, {"16-bit", 16, 1024, 512, 3, 1, 256, 0, false, false, 1},
                                      {"planes", 16, 700, 300, 2, 3, 300, 0, true, false, 1}, {"tiles wider than the image", 16, 500, 1024, 2, 1, 0, 512, false, false, 1},
                                      {"big-endian", 16, 1024, 256, 2, 1, 256, 0, false, true, 1}, {"predictor", 16, 1024, 512, 2, 1, 128, 0, false, false, 2}};
        for(const bool zstd : {false, true}){
            std::vector<std::string> paths;
            std::vector<std::vector<uint8_t>> data[2];
            for(const Kind &k : kinds){
                const uint64_t es = (uint64_t)k.bits/8, n = k.x*k.y*k.z*k.spp;
                std::vector<uint8_t> v(n*es), m(n*es);
                for(size_t i = 0; i < v.size(); i++) v[i] = (uint8_t)((i%7*31 + (i >> 9))*(paths.size() + 1));
                paths.push_back(dir + "/gpushortmany" + std::to_string(paths.size()) + ".tif");
                TIFF* tif = TIFFOpen(paths.back().c_str(), k.bigEndian ? "wb" : "wl");
                bool ok = tif != nullptr;
                for(uint64_t z = 0; z < k.z && ok; z++){
                    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)k.x);
                    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)k.y);
                    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)k.bits);
                    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)k.spp);
                    TIFFSetField(tif, TIFFTAG_COMPRESSION, zstd ? COMPRESSION_ZSTD : COMPRESSION_NONE);
                    if(zstd && k.predictor != 1) TIFFSetField(tif, TIFFTAG_PREDICTOR, k.predictor);
                    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, k.spp == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
                    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, k.planar ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
                    if(k.tile){ TIFFSetField(tif, TIFFTAG_TILEWIDTH, k.tile); TIFFSetField(tif, TIFFTAG_TILELENGTH, k.tile); }
                    else TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, k.rows);
                    const uint64_t rows = k.tile ? k.tile : k.rows, cols = k.tile ? k.tile : k.x;
                    std::vector<uint8_t> t(rows*cols*es);
                    // (one sample a pixel in each strip or tile)
                    for(uint64_t c = 0; c < k.spp; c++) for(uint64_t r0 = 0; r0 < k.y && ok; r0 += rows){
                        const uint64_t some = std::min(rows, k.y - r0), index = c*((k.y + rows - 1)/rows) + r0/rows;
                        std::fill(t.begin(), t.end(), (uint8_t)0x5A);
                        for(uint64_t r = 0; r < some; r++) for(uint64_t x = 0; x < k.x; x++)
                            std::memcpy(&t[(r*cols + x)*es], &v[(((z*k.y + r0 + r)*k.x + x)*k.spp + c)*es], es);
                        ok = (k.tile ? TIFFWriteEncodedTile(tif, (uint32_t)index, t.data(), (tmsize_t)t.size())
                                     : TIFFWriteEncodedStrip(tif, (uint32_t)index, t.data(), (tmsize_t)(some*cols*es))) >= 0;
                    }
                    ok = ok && TIFFWriteDirectory(tif);
                }
                if(tif) TIFFClose(tif);
                if(!ok){ std::printf("FAIL no file\n"); return 1; }
                for(uint64_t z = 0; z < k.z; z++) for(uint64_t y = 0; y < k.y; y++) for(uint64_t x = 0; x < k.x; x++) for(uint64_t c = 0; c < k.spp; c++)
                    std::memcpy(&m[(y + (x + (c + z*k.spp)*k.x)*k.y)*es], &v[(((z*k.y + y)*k.x + x)*k.spp + c)*es], es);
                data[0].push_back(v);
                data[1].push_back(m);
            }
            const std::vector<std::vector<int>> calls{{0, 1}, {1, 0}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}, {0, 1, 2, 3, 4, 5}, {1, 1}};
            for(size_t c = 0; c < calls.size(); c++) for(const bool flip : {false, true}){
                const std::vector<int> &call = calls[c];
                // (the outputs in the opposite order of the files, a page between them and at both ends; the last call's two in the files'
                // order, the second an allocation of its own right behind the first)
                const bool touch = c + 1 == calls.size();
                const uint64_t between = touch ? 0 : 4096;
                uint64_t all = between;
                std::vector<uint64_t> at(call.size());
                for(size_t n = 0; n < call.size(); n++){
                    const size_t i = touch ? n : call.size() - 1 - n;
                    at[i] = all;
                    all += (data[flip][(size_t)call[i]].size() + 15)/16*16 + between;
                }
                std::vector<uint8_t> want(all, 0xA5);
                std::string what;
                for(size_t i = 0; i < call.size(); i++){
                    const std::vector<uint8_t> &d = data[flip][(size_t)call[i]];
                    std::memcpy(&want[at[i]], d.data(), d.size());
                    what += std::string(i ? ", " : "") + kinds[(size_t)call[i]].what;
                }
                Ptr out = 0, block = 0;
                output(out, all);
                output(block, 64*MiB);
                if(touch) split(out, at[1]);
                std::vector<GpuTiffRead> reads;
                for(size_t i = 0; i < call.size(); i++) reads.push_back(GpuTiffRead{paths[(size_t)call[i]], {}, (void*)(uintptr_t)(out + at[i])});
                std::string wrong;
                for(const char* way : {"at ease", "short, by the CPU", "2 MiB free", "in a block"}){
                    gpuReleaseTiffBuffers();
                    setFree(way[0] == '2' || way[0] == 'i' ? 2*MiB : ease);
                    who(way[0] == 's' ? "shortread:3" : "");
                    GpuTiffScratch s;
                    s.base = (void*)(uintptr_t)block;
                    s.bytes = 64*MiB;
                    s.nothingCached = s.fillBlock = true;
                    std::memset((void*)out, 0xA5, all);
                    const bool ok = askedRead(reads, flip, nullptr, 2, e, way[0] == 'i' ? &s : nullptr) == 0;
                    const size_t bad = (size_t)(std::mismatch(want.begin(), want.end(), (const uint8_t*)out).first - want.begin());
                    if(!ok || bad < all) wrong += std::string(" ") + way + ": " + (ok ? "byte " + std::to_string(bad) + " of " + std::to_string(all) + (want[bad] == 0xA5 ? " (between the outputs?)" : "") : e.substr(0, 120));
                }
                who("");
                if(touch) split(out, 0);
                check(wrong.empty(), std::string("R9 ") + (zstd ? "zstd" : "none") + (flip ? ", MATLAB layout: " : ": ") + what + (touch ? ", their outputs touching: " : ": ") +
                                     (wrong.empty() ? touch ? "right" : "right, with nothing written between them" : "WRONG" + wrong));
                release(block);
                release(out);
            }
            for(const std::string &p : paths) unlink(p.c_str());
        }
    }
    // (slices of 1 MiB, a strip or more each)
    for(const char* codec : {"zstd", "none"}) for(const bool flip : {false, true}) for(const bool ample : {true, false}){
        const File f = stack("gpushortpinned", 48, flip, codec, 2);
        Ptr out = 0;
        output(out, f.v.size()*2);
        std::string wrong;
        for(const uint64_t most : {(uint64_t)20 << 20, (uint64_t)5 << 20, (uint64_t)1300 << 10, (uint64_t)0}){
            gpuReleaseTiffBuffers();
            setFree(ample ? ease : 0);
            const uint64_t bare = used();
            pinned(most);
            e.clear();
            const bool ok = read(f, out, e, 3);
            const bool as = most ? ok : !ok && e.find("Could not allocate pinned host memory") != std::string::npos;
            pinned(~0ull);
            if(!as) wrong += ", " + std::to_string(most >> 10) + " KiB: " + (ok ? "read" : "WRONG " + e.substr(0, 160));
            if(!ample && used() > bare) wrong += ", " + std::to_string((used() - bare) >> 10) + " KiB of GPU memory kept";
        }
        if(!read(f, out, e, 3)) wrong += ", with pinned memory again: WRONG " + e.substr(0, 160);
        check(wrong.empty(), std::string("R10 ") + codec + (flip ? ", MATLAB layout" : "") + (ample ? ", GPU memory free" : ", no GPU memory free") + ": pinned buffers of at most 20, 5 and 1.3 MiB, and none" +
                             (wrong.empty() ? ": right, and an error without any" : wrong));
        release(out);
        unlink(f.path.c_str());
    }
    // (tiles of 8 KiB, 6,144 of them. given: no request for pinned memory refused; the first two or four, which are those of its first buffer and
    // of both, and none after them; every one for more than 1 MiB, which is room for a few dozen tiles)
    for(const char* codec : {"zstd", "lzw"}) for(const uint64_t mb : {35, 0}){
        std::vector<uint16_t> v(x*y*48);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/3 + i%13)*2654435761u >> 20);
        const std::string path = dir + "/gpushorttiles.tif";
        if(writeTiffParallelHelper(path.c_str(), v.data(), 16, "w", x, y, 48, 0, false, codec, 1, 64, 1)){ std::printf("FAIL no file\n"); return 1; }
        Ptr out = 0;
        output(out, v.size()*2);
        std::string wrong;
        long parts[4] = {0, 0, 0, 0};
        for(int given = 0; given < 4; given++){
            setFree(ease);
            gpuReleaseTiffBuffers();
            const int had = buffers();
            setFree(mb*MiB);
            pinnedRefuse(0, given == 1 ? 2 : given == 2 ? 4 : 0);
            pinned(given == 3 ? MiB : ~0ull);
            std::memset((void*)out, 1, v.size()*2);
            e.clear();
            bool ok = false;
            setenv("CPPTIFF_GPU_PROFILE", "1", 1);
            const std::string text = printed([&]{ ok = askedRead({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, false, nullptr, 2, e) == 0; });
            unsetenv("CPPTIFF_GPU_PROFILE");
            pinnedRefuse(0, 0);
            pinned(~0ull);
            const size_t at = text.find(" reads in ");
            parts[given] = at == std::string::npos ? 0 : std::atol(text.c_str() + at + 10);
            if(!ok || std::memcmp((void*)out, v.data(), v.size()*2)) wrong += " WRONG " + e.substr(0, 160);
            if(had) wrong += " " + std::to_string(had) + " pinned buffers before it";
        }
        check(wrong.empty() && parts[0] > 0 && parts[1] <= 2*parts[0] + 2 && parts[2] <= 2*parts[0] + 2 && parts[3] <= 300, std::string("R22 ") + codec + ", 6144 tiles, " + std::to_string(mb) +
              " MiB free: " + std::to_string(parts[0]) + " parts, " + std::to_string(parts[1]) + " and " + std::to_string(parts[2]) + " with its first pinned buffer refused, and both, " + std::to_string(parts[3]) + " with at most 1 MiB a buffer" + wrong);
        release(out);
        unlink(path.c_str());
    }
    // (kind: as R8's, and 4 a strip a slice of 4 MiB, 5 strips of a row of 128 pixels, whose tables are bigger than their data)
    for(const char* codec : {"lzw", "zstd"}) for(const int kind : {0, 1, 2, 3, 4, 5, 6}){
        const uint64_t spp = kind == 3 ? 3 : 1, w = kind == 5 ? 128 : kind == 4 || kind == 6 ? 2048 : x, h = kind == 5 ? 4096 : kind == 4 ? 1024 : kind == 6 ? 2048 : y, z = kind == 5 ? 12 : (kind < 2 ? 80 : 32)*MiB/(w*h*2*spp);
        std::vector<uint16_t> v(w*h*z*spp);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/3 + i%13)*2654435761u >> (20 + (i >> 24)%3));
        // (every other slice noise: a strip that needs more than half of the pinned buffer, then one that needs little)
        uint32_t noise = 1;
        if(kind == 6) for(size_t i = 0; i < v.size(); i++){
            noise ^= noise << 13; noise ^= noise >> 17; noise ^= noise << 5;
            v[i] = (uint16_t)(i/(w*h) % 2 ? i/w : noise);
        }
        const std::string path = dir + "/gpushortpieces.tif";
        const bool flip = kind == 1 || kind == 3;
        if(kind < 4){ if(writeTiffParallelHelper(path.c_str(), v.data(), 16, "w", w, h, z, 0, flip, codec, 1, kind == 2 ? 512 : 0, spp)){ std::printf("FAIL no file\n"); return 1; } }
        else{
            TIFF* t = TIFFOpen(path.c_str(), "w");
            for(uint64_t s = 0; t && s < z; s++){
                const uint32_t rows = kind == 5 ? 1 : h;
                TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)w); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)h); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
                TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, rows); TIFFSetField(t, TIFFTAG_COMPRESSION, codec[0] == 'z' ? COMPRESSION_ZSTD : COMPRESSION_LZW);
                TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
                for(uint32_t r = 0; r < h/rows; r++) if(TIFFWriteEncodedStrip(t, r, v.data() + s*w*h + r*rows*w, (tmsize_t)(rows*w*2)) < 0){ std::printf("FAIL no file\n"); return 1; }
                TIFFWriteDirectory(t);
            }
            if(!t){ std::printf("FAIL no file\n"); return 1; }
            TIFFClose(t);
        }
        Ptr out = 0, block = 0;
        output(out, v.size()*2);
        const uint64_t room = 128*MiB;
        output(block, room);
        auto read = [&](GpuTiffScratch* s){
            std::memset((void*)out, 1, v.size()*2);
            e.clear();
            return askedRead({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, flip, nullptr, 2, e, s) == 0 && !std::memcmp((void*)out, v.data(), v.size()*2);
        };
        // (nvCOMP started, so that every read may borrow. No read made again on the CPU: strips overwritten on their way to the GPU fail their
        // check there, and would be read again, right)
        setFree(ease);
        read(nullptr);
        setenv("CPPTIFF_GPU_TEST_NO_CPU", "1", 1);
        std::string seen, wrong;
        // (half: a block of half the need, or the smallest that the read takes, whose parts are smaller. Strips of a row are so many in any part that
        // such a read borrows nothing by itself, see borrowStreams)
        for(const uint64_t mb : {24, 17, 2}) for(const bool half : {false, true}){
            uint64_t alone = 0, asked = 0, filled = 0;
            long pieces = 0;
            who(half && kind != 5 ? "" : "shortread:0");
            for(const bool lends : {false, true}){
                setFree(ease);
                gpuReleaseTiffBuffers();
                setFree(mb*MiB);
                if(!lends){
                    if(!read(nullptr)) wrong += " alone with " + std::to_string(mb) + " MiB free: " + e.substr(0, 120);
                    alone = pinnedHeld();
                    continue;
                }
                GpuTiffScratch asks, fills;
                asks.askShort = true;
                const bool went = read(&asks);
                asked = filled = pinnedHeld();
                if(asks.isShort && asks.pinning <= 0) wrong += " said to have pinned for " + std::to_string(asks.pinning) + " s";
                if(!asks.isShort){ if(!went) wrong += " asking with " + std::to_string(mb) + " MiB free: " + e.substr(0, 120); continue; }
                fills.base = (void*)(uintptr_t)block;
                fills.bytes = std::min<uint64_t>(room, half ? std::max(asks.needed/2, asks.least) : asks.needed);
                fills.nothingCached = fills.fillBlock = true;
                bool ok = false;
                setenv("CPPTIFF_GPU_PROFILE", "1", 1);
                pieces = said("through pinned memory in", [&]{ ok = read(&fills); });
                unsetenv("CPPTIFF_GPU_PROFILE");
                if(!ok) wrong += " in a block with " + std::to_string(mb) + " MiB free: " + e.substr(0, 120);
                filled = pinnedHeld();
                seen += (seen.empty() ? "" : ", ") + std::to_string(mb) + (half ? " MiB free, half the need: " : " MiB free: ") + std::to_string(filled >> 10) + " KiB pinned" + (pieces ? ", in pieces" : ", whole");
            }
            if(asked != alone || filled != alone) wrong += " with " + std::to_string(mb) + " MiB free " + std::to_string(alone >> 10) + " KiB pinned alone, " + std::to_string(asked >> 10) + " asking, " + std::to_string(filled >> 10) + " after the block";
        }
        who("");
        unsetenv("CPPTIFF_GPU_TEST_NO_CPU");
        check(wrong.empty() && seen.find("in pieces") != std::string::npos, std::string("R11 ") + codec + (kind == 6 ? ", a strip a slice, big and small in turn" : kind == 5 ? ", strips of a row" : kind == 4 ? ", a strip a slice" : kind == 3 ? ", RGB, MATLAB layout" : kind == 1 ? ", MATLAB layout" : kind == 2 ? ", narrow tiles" : "") +
              ": " + (wrong.empty() ? "right, " + seen : "WRONG" + wrong));
        // (a part whose temporary memory finds no room once its pieces are on their way: it is tried again, and the buffers they go to are let go.
        // With several amounts of memory free: a plain read sends pieces only where two of its parts fit; one of zstd here goes whole or by the CPU)
        if(kind < 2){
            std::string bad, sent;
            earlyAll += freedInUse();
            long early = 0;
            for(const uint64_t mb : {20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 128, 160, 200, 260}){
                setFree(ease);
                gpuReleaseTiffBuffers();
                setFree(mb*MiB);
                who("temproom:0");
                bool ok = false;
                setenv("CPPTIFF_GPU_PROFILE", "1", 1);
                const long pieces = said("through pinned memory in", [&]{ ok = read(nullptr); });
                unsetenv("CPPTIFF_GPU_PROFILE");
                who("");
                const long now = freedInUse();
                early += now;
                if(!ok || now) bad += " with " + std::to_string(mb) + " MiB free: " + (ok ? "" : "WRONG " + e.substr(0, 120) + ", ") + std::to_string(now) + " buffers let go before the copies to them ended";
                if(pieces) sent += " " + std::to_string(mb);
            }
            earlyAll += early;
            check(bad.empty() && (!sent.empty() || codec[0] == 'z'), std::string("R13 ") + codec + (kind ? ", MATLAB layout" : "") + ", no room for a part's temporary memory, its strips on their way: " + (bad.empty() ? "right" : bad) +
                  (sent.empty() ? ", never in pieces" : ", in pieces with" + sent + " MiB free"));
        }
        // (a part refused once it is all queued: each way's first part, and its second)
        if(kind < 2) for(const bool lends : {false, true}){
            std::string after;
            for(const char* part : {"part:0", "part:1"}){
                setFree(ease);
                gpuReleaseTiffBuffers();
                setFree(16*MiB);
                who("shortread:0");
                GpuTiffScratch asks, fills;
                asks.askShort = true;
                if(lends) read(&asks);
                fills.base = (void*)(uintptr_t)block;
                fills.bytes = std::min<uint64_t>(room, asks.needed);
                fills.nothingCached = fills.fillBlock = true;
                who(std::string(lends ? "shortread:0," : "shortread:3,") + part);
                const bool ok = read(lends ? &fills : nullptr);
                std::memset((void*)out, 7, v.size()*2);
                std::memset((void*)block, 7, room);
                // (what is left to copy is copied now)
                late(1);
                const std::vector<uint8_t> want(v.size()*2, 7);
                const bool still = !std::memcmp((void*)out, want.data(), want.size()) && std::all_of((const uint8_t*)block, (const uint8_t*)block + room, [](const uint8_t q){ return q == 7; });
                if(!still) after += std::string(" written after ") + part;
                if(ok && (!lends || part[5] == '0')) after += std::string(" no error with ") + part;
            }
            who("");
            check(after.empty(), std::string("R12 ") + codec + (kind ? ", MATLAB layout" : "") + (lends ? ", in a block" : ", by the CPU") + ": a read that fails as its first or second part is queued" + (after.empty() ? " writes nothing afterwards" : after));
        }
        setFree(ease);
        if(!read(nullptr)) check(false, std::string("R12 ") + codec + ": the next read " + e.substr(0, 200));
        release(block);
        release(out);
        unlink(path.c_str());
    }
    {
        // (strips of 40 MiB: each a part of its own on the CPU's way, whose parts have 64 MiB)
        const Strips f = stripFile("gpushortheavy", COMPRESSION_LZW, {40, 40, 40, 40}, false), noise = stripFile("gpushortnoise", COMPRESSION_LZW, {40, 40, 40}, true);
        Ptr out = 0, block = 0;
        output(out, 160*MiB);
        output(block, 256*MiB);
        who("");
        // (strips of noise, 53 MiB once stored: two parts of a strip need more than is free, one has room. Those of f, 3 MiB stored: no room for
        // one at 24 MiB, although there is for its stored bytes, and at 66 for one but not for two, by what the driver says)
        struct Way { const char* what; const Strips &f; uint64_t mb; bool none; int pins; bool gpu; };
        for(const Way &w : {Way{"room for a strip at a time", noise, 130, false, 1, true}, Way{"no room for one", f, 24, false, 2, false}, Way{"room for one reported, and refused", f, 66, true, 1, false}}){
            setFree(ease);
            gpuReleaseTiffBuffers();
            const uint64_t before = used();
            const int had = buffers();
            setFree(w.mb*MiB);
            if(w.none) allow(0);
            bool ok = false;
            setenv("CPPTIFF_GPU_PROFILE", "1", 1);
            const bool gpu = !said("strips decoded on the host and placed", [&]{ ok = readStrips({&w.f}, out, nullptr); });
            unsetenv("CPPTIFF_GPU_PROFILE");
            check(ok && !had && buffers() == w.pins && gpu == w.gpu && used() <= before, std::string("R15 strips of 40 MiB, ") + w.what + ": " + (ok ? "right" : "WRONG: " + e.substr(0, 200)) + (gpu ? ", by the GPU" : ", by the CPU") +
                  ", pinned " + pinnedNow() + " (" + std::to_string(w.pins) + " wanted" + (had ? ", " + std::to_string(had) + " before it" : "") + ")");
        }
        std::string wrong, seen;
        for(const uint64_t mb : {2, 20, 60}){
            setFree(ease);
            gpuReleaseTiffBuffers();
            setFree(mb*MiB);
            GpuTiffScratch asks, fills;
            asks.askShort = true;
            readStrips({&f}, out, &asks);
            if(!asks.isShort || asks.least >= asks.needed || asks.least > 256*MiB){ wrong += " with " + std::to_string(mb) + " MiB free: least " + std::to_string(asks.least >> 20) + " of " + std::to_string(asks.needed >> 20) + " MiB needed"; continue; }
            fills.base = (void*)(uintptr_t)block;
            fills.bytes = asks.least;
            fills.nothingCached = fills.fillBlock = true;
            if(!readStrips({&f}, out, &fills)) wrong += " with " + std::to_string(mb) + " MiB free, a block of " + std::to_string(asks.least >> 20) + " MiB: " + e.substr(0, 200);
            seen += " " + std::to_string(asks.least >> 20);
        }
        check(wrong.empty(), "R16 strips of 40 MiB, the least block with 2, 20 and 60 MiB free:" + seen + " MiB, read in each" + (wrong.empty() ? "" : ". WRONG" + wrong));
        setFree(ease);
        gpuReleaseTiffBuffers();
        setFree(90*MiB);
        const uint64_t before = used();
        who("part:1");
        const bool ok = readStrips({&f}, out, nullptr);
        who("");
        const uint64_t after = used();
        check(!ok && after <= before, std::string("R17 a read short of GPU memory that fails at its second part") + (ok ? ": NO ERROR" : "") + ": " + std::to_string((after - std::min(after, before)) >> 20) + " MiB of GPU memory kept");
        // (R27: the caller's work would go on for 5 s more. Deflate is never said to be short, and no read is once one has timed out)
        {
            const Strips l = stripFile("gpushorttelll", COMPRESSION_LZW, {4, 4, 4, 4, 4, 4, 4, 4}, true), z = stripFile("gpushorttellz", COMPRESSION_ZSTD, {4, 4, 4, 4, 4, 4, 4, 4}, true);
            std::string late, seen;
            who("shortread:0");
            for(const Strips* q : {&l, &z}) for(const bool flip : {false, true}) for(const uint64_t mb : {24, 40}){
                gpuReleaseTiffBuffers();
                setFree(mb*MiB);
                only(callers);
                hang(1);
                wipe(out, 1, 16, callers);
                std::atomic<bool> back{false}, gone{false};
                std::thread t([&]{ for(int i = 0; i < 100 && !back; i++) std::this_thread::sleep_for(std::chrono::milliseconds(50)); gone = true; hang(0); });
                GpuTiffScratch asks;
                asks.askShort = true;
                const auto t0 = std::chrono::steady_clock::now();
                const bool read = !askedRead({GpuTiffRead{q->path, {}, (void*)(uintptr_t)out}}, flip, callers, 2, e, &asks);
                const bool waited = gone;
                seen += (seen.empty() ? "" : ", ") + std::to_string((int)(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()*1e3));
                back = true;
                t.join();
                only(nullptr);
                if(read || !asks.isShort || waited) late += std::string(" ") + (q == &l ? "lzw" : "zstd") + (flip ? " flipped" : "") + " with " + std::to_string(mb) + " MiB free: " + (read ? "read" : asks.isShort ? "told" : e.substr(0, 200)) + (waited ? " AFTER THAT WORK;" : ";");
            }
            who("");
            setFree(ease);
            check(late.empty(), "R27 a read says that it is short while its caller's work before it goes on, after " + seen + " ms" + (late.empty() ? "" : ". WRONG" + late));
            for(const Strips* q : {&l, &z}) unlink(q->path.c_str());
        }
        // (R19: strips of noise, so that each goes over in pieces of its own and the read waits for the first one's copy to send the next. The
        // work goes on without end, each wait of the read's for its time limit: one limit, beside what the same read takes where the work ends,
        // which a slow build makes long; four strips, since the GPU is not worth it for fewer. 2: where the caller's work before the read goes on for as long and
        // 2 s more, the first piece goes over only once that has ended. Before the read that times out, after which none is said to be short)
        const Strips pieces = stripFile("gpushortpieces", COMPRESSION_LZW, {24, 24, 24, 24}, true);
        double took[2] = {0, 0};
        bool told = true, came[2] = {false, false}, behind = false;
        std::string text;
        for(const int without : {0, 2, 1}){
            setFree(16*MiB);
            GpuTiffScratch asks, fills;
            asks.askShort = true;
            readStrips({&pieces}, out, &asks);
            told = told && asks.isShort;
            fills.base = (void*)(uintptr_t)block;
            fills.bytes = std::min<uint64_t>(256*MiB, asks.needed);
            fills.nothingCached = fills.fillBlock = true;
            if(without == 2){
                only(callers);
                hang(1);
                wipe(out, 1, 16, callers);
                std::atomic<bool> gone{false};
                std::thread t([&]{ std::this_thread::sleep_for(std::chrono::duration<double>(took[0] + 2)); gone = true; hang(0); });
                behind = !askedRead({GpuTiffRead{pieces.path, {}, (void*)(uintptr_t)out}}, false, callers, 2, e, &fills) && gone;
                t.join();
                only(nullptr);
                continue;
            }
            if(without){ setenv("CPPTIFF_GPU_TIMEOUT", "4", 1); hang(1); }
            const auto t0 = std::chrono::steady_clock::now();
            came[without] = readStrips({&pieces}, out, &fills);
            took[without] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            text = e;
            if(without){ hang(0); unsetenv("CPPTIFF_GPU_TIMEOUT"); }
        }
        setFree(ease);
        const bool next = readStrips({&f}, out, nullptr);
        const bool timedOut = text.find("did not finish this read within CPPTIFF_GPU_TIMEOUT") != std::string::npos;
        char line[160];
        std::snprintf(line, sizeof line, "%.1f s where they end, %s after %.1f s where not", took[0], came[1] ? "NO ERROR" : "an error", took[1]);
        check(behind && told && came[0] && !came[1] && timedOut && took[1] < took[0] + 6 && next, std::string("R19 copies into a block, a time limit of 4 s: ") + line + (told ? "" : ", NOT TOLD THAT IT IS SHORT") + (behind ? "" : ", NOT BEHIND THE CALLER'S WORK") + (came[1] || timedOut ? "" : ", ANOTHER ERROR: " + text.substr(0, 200)) +
              (next ? ", the next read right" : ", the next read: " + e.substr(0, 200)));
        release(block);
        release(out);
        unlink(f.path.c_str());
        unlink(noise.path.c_str());
        unlink(pieces.path.c_str());
    }
    {
        // (R23: the other call waits for its part, held there by the stand-in, while the short one fails. What that one had on the GPU cannot be
        // freed then: it goes as the other ends. Were it left with its slot, it would stay until the next short read)
        const Strips f = stripFile("gpushortbeside0", COMPRESSION_LZW, {40, 40, 40, 40}, false), other = stripFile("gpushortbeside1", COMPRESSION_LZW, {8}, false);
        Ptr out = 0, outOther = 0;
        output(out, 160*MiB);
        output(outOther, 8*MiB);
        gpuReleaseTiffBuffers();
        const bool alone = readStrips({&other}, outOther, nullptr);
        const uint64_t before = used();
        std::memset((void*)outOther, 1, 8*MiB);
        std::string theirs;
        bool right = false;
        std::thread t([&]{
            setCtx(ctx);
            holdOn(1);
            right = !askedRead({GpuTiffRead{other.path, {}, (void*)(uintptr_t)outOther}}, false, nullptr, 2, theirs) && !std::memcmp((void*)outOther, other.v[0].data(), other.v[0].size());
        });
        for(int i = 0; i < 60000 && !isHeld(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool beside = isHeld();
        setFree(90*MiB);
        who("part:1");
        const bool ok = readStrips({&f}, out, nullptr);
        who("");
        const std::string text = e.substr(0, 200);
        const bool still = isHeld();
        const uint64_t during = used();
        holdOn(0);
        t.join();
        const uint64_t after = used();
        check(alone && beside && still && !ok && right && during > before && after <= before, "R23 a short read that fails at its second part while another call is under way" + std::string(beside && still ? "" : " (NOT SO)") + (ok ? ": NO ERROR" : "") + ": " +
              std::to_string((during - std::min(during, before)) >> 20) + " MiB of GPU memory more until that one ends, " + std::to_string((after - std::min(after, before)) >> 20) + " after it, which came out " + (right ? "right" : "WRONG " + theirs.substr(0, 200)) + (ok ? "" : " (" + text + ")"));
        release(out);
        release(outOther);
        unlink(f.path.c_str());
        unlink(other.path.c_str());
    }
    {
        // (the first strip fills the first slot's pinned buffer; the second, small once stored, needs more GPU memory than that slot's buffers
        // have, so that its slot tries again once a buffer was refused; then its slot finds no pinned memory)
        const Strips a = stripFile("gpushortslot0", COMPRESSION_LZW, {10}, true), b = stripFile("gpushortslot1", COMPRESSION_LZW, {40}, false);
        Ptr out = 0;
        output(out, 50*MiB);
        setenv("CPPTIFF_GPU_PART_MAX_MB", "40", 1);
        std::string wrong;
        for(int first = 0; first < 10; first++){
            setFree(ease);
            gpuReleaseTiffBuffers();
            setFree(200*MiB);
            refuse(first, 1);
            pinnedRefuse(1, 1000000);
            alarm(60);
            if(!readStrips({&a, &b}, out, nullptr)) wrong += " buffer " + std::to_string(first) + " refused: " + e.substr(0, 200);
            alarm(0);
            refuse(0, 0);
            pinnedRefuse(0, 0);
        }
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        check(wrong.empty(), "R18 one pinned buffer to be had, and one GPU buffer refused, each in turn: " + (wrong.empty() ? std::string("right") : "WRONG" + wrong));
        release(out);
        unlink(a.path.c_str());
        unlink(b.path.c_str());
    }
    {
        // (slots 0 and 1 are left with big pinned buffers by a read that goes by the CPU, slot 0 with GPU buffers too, which hold a part of the read
        // looked at but for its stored bytes; slot 4 with all that such a part needs. Slots 2 and 3 are those of the call beside it. Masks: a part
        // takes next to nothing once stored. Set up step by step, since readers that run freely do not get there: a slot that no call uses must
        // still hold a much smaller pinned buffer at the moment the read makes the buffers of its second part. Only the reads with
        // CPPTIFF_GPU_STRICT=1 can get there: the others send two parts at a time, in buffers of the bytes asked, which are made without a turn)
        const auto letGo = (void(*)(int))fn("fake_letgo");
        auto mask = [&](const std::string &name, const uint64_t z, const int codec, const uint32_t every){
            File f{dir + "/" + name + ".tif", std::vector<uint16_t>(x*y*z), false};
            uint32_t g = 7;
            uint16_t now = 1;
            for(auto &v : f.v){
                g ^= g << 13; g ^= g >> 17; g ^= g << 5;
                if(every && g%every == 0) now = (uint16_t)((g >> 16)%5);
                v = now;
            }
            TIFF* const t = TIFFOpen(f.path.c_str(), "w");
            bool ok = t != nullptr;
            for(uint64_t s = 0; ok && s < z; s++){
                TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)x); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
                TIFFSetField(t, TIFFTAG_COMPRESSION, codec); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 64);
                for(uint32_t r = 0; r < y/64; r++) ok = TIFFWriteEncodedStrip(t, r, &f.v[(s*y + r*64)*x], (tmsize_t)x*128) >= 0 && ok;
                ok = TIFFWriteDirectory(t) && ok;
            }
            if(t) TIFFClose(t);
            if(!ok){ std::printf("FAIL no file\n"); std::exit(1); }
            return f;
        };
        const File raw = mask("gpushortraw", 120, COMPRESSION_NONE, 330), a = mask("gpushortmaska", 56, COMPRESSION_LZW, 0), b = mask("gpushortmaskb", 60, COMPRESSION_LZW, 300),
                   f = mask("gpushortmask", 120, COMPRESSION_LZW, 330), beside = mask("gpushortmaskc", 1, COMPRESSION_LZW, 0);
        Ptr out = 0, outA = 0, outBeside = 0;
        output(out, f.v.size()*2);
        output(outA, a.v.size()*2);
        output(outBeside, beside.v.size()*2);
        setenv("CPPTIFF_GPU_TEST_NO_CPU", "1", 1);
        for(const bool strict : {false, true}) for(const uint64_t mb : {30, 58}){
            setFree(ease);
            gpuReleaseTiffBuffers();
            std::string wrong, errA, errBeside;
            bool okA = false, okBeside = false;
            auto await = [&]{ for(int i = 0; i < 60000 && !isHeld(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(1)); if(!isHeld()) wrong += " NOT HELD"; };
            setFree(60*MiB);
            if(!read(raw, out, e, 1)) wrong += " the uncompressed one: " + e.substr(0, 200);
            setFree(ease);
            std::thread first([&]{ setCtx(ctx); holdOn(1); okA = read(a, outA, errA, 1); });
            await();
            // (held: that of the thread that came last)
            std::atomic<bool> in{false};
            std::thread other([&]{ setCtx(ctx); holdOn(1); in = true; okBeside = read(beside, outBeside, errBeside, 1); });
            for(int i = 0; i < 60000 && (!in || pinnedHeld() == 0); i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if(!read(b, out, e, 1)) wrong += " the one before: " + e.substr(0, 200);
            letGo(1);
            first.join();
            setFree(mb*MiB);
            setenv("CPPTIFF_GPU_STRICT", strict ? "1" : "0", 1);
            alarm(60);
            if(!read(f, out, e, 1)) wrong += " WRONG: " + e.substr(0, 200);
            alarm(600);
            setenv("CPPTIFF_GPU_STRICT", "0", 1);
            holdOn(0);
            other.join();
            if(!okA || !okBeside) wrong += " one of the others: " + errA.substr(0, 200) + errBeside.substr(0, 200);
            check(wrong.empty(), "R28 a short read beside another call, " + std::to_string(mb) + " MiB free" + (strict ? ", CPPTIFF_GPU_STRICT=1" : "") + ", buffers of an ended read in reach: " + (wrong.empty() ? "right" : wrong));
        }
        unsetenv("CPPTIFF_GPU_TEST_NO_CPU");
        release(out); release(outA); release(outBeside);
        for(const File* q : {&raw, &a, &b, &f, &beside}) unlink(q->path.c_str());
    }
    const long early = earlyAll + freedInUse();
    check(!early, "R14 no buffer let go in any read before the copies to it ended (" + std::to_string(early) + ")");
    check(toldShort > 0, "reads were told that they are short of memory: " + std::to_string(toldShort.load()));
    std::printf("%d of %d GPU shortage checks passed\n", total_ - failures, total_);
    return failures ? 1 : 0;
}
