// The list of a GPU read's strips, which the library makes at once in its full size, without a GPU: tests/fakecuda.cpp stands in for the driver and
// tests/fakenvcomp6.cpp for nvCOMP. Grown by doubling it takes as much memory again, which the C library may give back after each read, and the next one touches
// new pages for: with 32,768 strips about 2,000 of them. This program's malloc counts what the reads ask for (glibc only).
// Usage: gpuListTest <folder>; needs the environment that CMakeLists.txt gives its test. Every read is checked for its values
//   L1 a stack of 128 slices of 256 LZW or zstd strips: the list is made once, no block of half its size or a quarter beside it
//   L2 a batch of 64 stacks of 512 strips: the list grows by doubling at least, not by a file's strips each time
//   L3 one call that reads LZW, zstd and uncompressed strips and tiles of deflate: each file's own values, whichever kind comes first
//   L4 calls of several parts, whose later ones hold other kinds of strips than the first, of one strip and of strips the CPU decodes: the files' own values
//   L5 small files that name 2^31 or 2^24 strips, with as long tables of strips named and with short ones: refused when they are opened, and no memory taken by the
//      number they name
#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "tiffio.h"
typedef unsigned long long Ptr;
#ifndef __GLIBC__
int main(){ std::printf("skipped: this test counts glibc's malloc\n"); return 77; }
#else
// (the sizes asked for from `least` bytes up, in the order asked)
static std::atomic<bool> counting{false};
static std::atomic<size_t> least{0}, asked{0};
static size_t sizes[4096];
extern "C" void* __libc_malloc(size_t);
extern "C" void* malloc(const size_t n){
    if(counting.load(std::memory_order_relaxed) && n >= least.load(std::memory_order_relaxed)){
        const size_t i = asked++;
        if(i < 4096) sizes[i] = n;
    }
    return __libc_malloc(n);
}
static int total_ = 0, failures = 0;
static void check(const bool ok, const std::string &what){
    total_++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}
// (a read that crashes is a failed check too)
static void crashed(int){
    static const char text[] = "FAIL a read crashed, after the last check above\n";
    const ssize_t n = write(1, text, sizeof(text) - 1);
    _exit(n < 0 ? 3 : 1);
}
int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    alarm(600);
    for(const int sig : {SIGSEGV, SIGBUS, SIGABRT, SIGFPE}) std::signal(sig, crashed);
    void* lib = dlopen("libcuda.so.1", RTLD_NOW);
    auto fn = [&](const char* n){ return lib ? dlsym(lib, n) : nullptr; };
    const auto setFree = (void(*)(uint64_t))fn("fake_free");
    const auto take = (int(*)(Ptr*, size_t))fn("cuMemAlloc_v2");
    const auto retain = (int(*)(void**, int))fn("cuDevicePrimaryCtxRetain");
    const auto setCtx = (int(*)(void*))fn("cuCtxSetCurrent");
    if(!setFree){ std::printf("FAIL the driver found is not the stand-in, which CMakeLists.txt puts first in this test's LD_LIBRARY_PATH\n"); return 1; }
    std::string why, e;
    if(!gpuReadTiffAvailable(why)){ std::printf("FAIL the stand-in driver was not taken: %s\n", why.c_str()); return 1; }
    void* ctx = nullptr;
    retain(&ctx, 0);
    setCtx(ctx);
    setFree((uint64_t)6 << 30);
    const uint64_t x = 64, KiB = 1024, MiB = 1 << 20;
    // (slices of 64 pixels a row in strips of one row, or in tiles of 16)
    auto stack = [&](const std::string &name, const int codec, const uint64_t z, const uint32_t y, std::vector<uint16_t> &v, const bool tiles = false, const bool lsb = false){
        const std::string path = dir + "/" + name + ".tif";
        v.resize(x*y*z);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/3 + i%13)*2654435761u >> 24);
        TIFF* const t = TIFFOpen(path.c_str(), "w");
        bool ok = t != nullptr;
        for(uint64_t s = 0; ok && s < z; s++){
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)x); TIFFSetField(t, TIFFTAG_IMAGELENGTH, y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_COMPRESSION, codec); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            if(lsb) TIFFSetField(t, TIFFTAG_FILLORDER, FILLORDER_LSB2MSB);
            if(tiles){
                TIFFSetField(t, TIFFTAG_TILEWIDTH, (uint32_t)x); TIFFSetField(t, TIFFTAG_TILELENGTH, 16);
                for(uint32_t r = 0; ok && r < y; r += 16) ok = TIFFWriteEncodedTile(t, r/16, v.data() + (s*y + r)*x, (tmsize_t)x*32) >= 0;
            }
            else TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 1);
            for(uint32_t r = 0; ok && !tiles && r < y; r++) ok = TIFFWriteEncodedStrip(t, r, v.data() + (s*y + r)*x, (tmsize_t)x*2) >= 0;
            ok = TIFFWriteDirectory(t) && ok;
        }
        if(t) TIFFClose(t);
        if(!ok){ std::printf("FAIL %s was not written\n", path.c_str()); std::exit(1); }
        return path;
    };
    // (the sizes that f asks for, from n bytes up, the biggest first)
    auto asks = [&](const size_t n, auto f){
        least = n;
        asked = 0;
        counting = true;
        f();
        counting = false;
        std::vector<size_t> s(sizes, sizes + std::min<size_t>(asked, 4096));
        std::sort(s.rbegin(), s.rend());
        return s;
    };
    auto text = [&](const std::vector<size_t> &s){ std::string t; for(size_t i = 0; i < s.size() && i < 12; i++) t += (i ? ", " : "") + std::to_string(s[i]/KiB); return s.empty() ? std::string("none") : t + " KiB"; };
    Ptr out = 0;
    if(take(&out, 64*MiB)){ std::printf("FAIL no output\n"); return 1; }
    for(const bool z : {false, true}){
        std::vector<uint16_t> v;
        const std::string path = stack(z ? "zstd" : "lzw", z ? COMPRESSION_ZSTD : COMPRESSION_LZW, 128, 256, v);
        bool ok = true;
        std::vector<size_t> s;
        for(int i = 0; i < 3; i++){
            GpuTiffRead r;
            r.fileName = path; r.zRange = {0, 128}; r.out = (void*)out;
            std::memset((void*)out, 7, v.size()*2);
            const auto got = asks(256*KiB, [&]{ ok = !gpuReadTiff({r}, false, nullptr, 2, e) && ok; });
            ok = ok && !std::memcmp((void*)out, v.data(), v.size()*2);
            if(i == 2) s = got;
        }
        const std::string what = std::string("L1 32,768 ") + (z ? "zstd" : "LZW") + " strips: ";
        check(ok, what + "read right" + (ok ? "" : ": " + e));
        check(!s.empty() && s[0] >= 2*MiB && (s.size() < 2 || s[1] < s[0]/4), what + "the list made once, asked for: " + text(s));
    }
    {
        std::vector<uint16_t> v;
        const std::string path = stack("batch", COMPRESSION_LZW, 2, 256, v);
        std::vector<GpuTiffRead> rs(64);
        for(size_t i = 0; i < rs.size(); i++){ rs[i].fileName = path; rs[i].zRange = {0, 2}; rs[i].out = (void*)(out + i*v.size()*2); }
        bool ok = true;
        std::vector<size_t> s;
        for(int i = 0; i < 3; i++){
            std::memset((void*)out, 7, rs.size()*v.size()*2);
            s = asks(48*KiB, [&]{ ok = !gpuReadTiff(rs, false, nullptr, 2, e) && ok; });
            for(size_t k = 0; k < rs.size(); k++) ok = ok && !std::memcmp((void*)(out + k*v.size()*2), v.data(), v.size()*2);
        }
        // (the list's blocks from 512 strips to 32,768: 64, 128 KiB and so on)
        check(ok, "L2 64 reads of 512 strips: read right" + (ok ? std::string() : ": " + e));
        check(s.size() <= 24, "L2 64 reads of 512 strips: " + std::to_string(s.size()) + " blocks of 48 KiB or more asked for, at most 24: " + text(s));
    }
    {
        const int codecs[4] = {COMPRESSION_LZW, COMPRESSION_ZSTD, COMPRESSION_NONE, COMPRESSION_ADOBE_DEFLATE};
        std::vector<uint16_t> v[4];
        std::string path[4];
        for(int k = 0; k < 4; k++) path[k] = stack("kind" + std::to_string(k), codecs[k], 2 + k, 64, v[k], k == 3);
        for(int first = 0; first < 4; first++){
            std::vector<GpuTiffRead> rs(4);
            for(int i = 0; i < 4; i++){ const int k = (first + i) % 4; rs[i].fileName = path[k]; rs[i].zRange = {0, (uint64_t)(2 + k)}; rs[i].out = (void*)(out + i*MiB); }
            std::memset((void*)out, 7, 4*MiB);
            bool ok = !gpuReadTiff(rs, false, nullptr, 2, e);
            for(int i = 0; i < 4; i++){ const auto &w = v[(first + i) % 4]; ok = ok && !std::memcmp((void*)(out + i*MiB), w.data(), w.size()*2); }
            check(ok, "L3 four kinds of strips in one call, from kind " + std::to_string(first) + " on: read right" + (ok ? std::string() : ": " + e));
        }
    }
    // (parts of 1 MiB: each part's kinds of strips are looked up anew, its last strip's too. No read may turn to the CPU reader, which would hide a part laid out
    // wrongly. LZW whose bits are in the other order is decoded by the CPU and copied with the uncompressed strips)
    setenv("CPPTIFF_GPU_PART_MAX_MB", "1", 1);
    setenv("CPPTIFF_GPU_TEST_NO_CPU", "1", 1);
    {
        struct File { int codec; uint64_t z; uint32_t y; bool lsb; };
        struct Call { const char* what; std::vector<File> files; };
        const int L = COMPRESSION_LZW, Z = COMPRESSION_ZSTD, N = COMPRESSION_NONE;
        for(const Call &c : {Call{"2 MiB of LZW, then zstd", {{L, 32, 512, false}, {Z, 4, 512, false}}}, Call{"2 MiB of zstd, then uncompressed", {{Z, 32, 512, false}, {N, 4, 512, false}}},
                             Call{"LZW, then one uncompressed strip", {{L, 2, 64, false}, {N, 1, 1, false}}}, Call{"one LZW strip", {{L, 1, 1, false}}}, Call{"one uncompressed strip", {{N, 1, 1, false}}},
                             Call{"LZW decoded by the CPU", {{L, 2, 64, true}}}, Call{"2 MiB of LZW, then LZW decoded by the CPU", {{L, 32, 512, false}, {L, 4, 512, true}}}}){
            std::vector<std::vector<uint16_t>> v(c.files.size());
            std::vector<GpuTiffRead> rs(c.files.size());
            for(size_t i = 0; i < rs.size(); i++){
                const File &f = c.files[i];
                rs[i].fileName = stack("part" + std::to_string(i), f.codec, f.z, f.y, v[i], false, f.lsb);
                rs[i].zRange = {0, f.z};
                rs[i].out = (void*)(out + i*4*MiB);
            }
            std::memset((void*)out, 7, rs.size()*4*MiB);
            e.clear();
            bool ok = !gpuReadTiff(rs, false, nullptr, 2, e);
            for(size_t i = 0; i < rs.size(); i++) ok = ok && !std::memcmp(rs[i].out, v[i].data(), v[i].size()*2);
            check(ok, std::string("L4 parts of 1 MiB, ") + c.what + ": read right" + (ok ? std::string() : ": " + (e.empty() ? std::string("other values") : e)));
        }
    }
    unsetenv("CPPTIFF_GPU_PART_MAX_MB");
    unsetenv("CPPTIFF_GPU_TEST_NO_CPU");
    // (BigTIFFs of one pixel a row and one row a strip; the two tables of strips are said to have `count` entries, from the file's 16th byte on)
    for(const uint64_t rows : {(uint64_t)1 << 31, (uint64_t)1 << 24}) for(const int codec : {COMPRESSION_LZW, COMPRESSION_NONE}) for(const uint64_t count : {rows, (uint64_t)512}){
        std::string b("II\x2b\0\x08\0\0\0", 8);
        auto put = [&](const uint64_t n, const int bytes){ for(int i = 0; i < bytes; i++) b += (char)(n >> 8*i); };
        put(16 + 4096, 8);
        for(int i = 0; i < 512; i++) put(1, 8);
        const uint64_t tags[10][4] = {{256, 4, 1, 1}, {257, 4, 1, rows}, {258, 3, 1, 16}, {259, 3, 1, (uint64_t)codec}, {262, 3, 1, 1}, {273, 16, count, 16}, {277, 3, 1, 1}, {278, 4, 1, 1}, {279, 16, count, 16}, {339, 3, 1, 2}};
        put(10, 8);
        for(const auto &t : tags){ put(t[0], 2); put(t[1], 2); put(t[2], 8); put(t[3], 8); }
        put(0, 8);
        const std::string path = dir + "/named.tif";
        FILE* const f = std::fopen(path.c_str(), "wb");
        const bool made = f && std::fwrite(b.data(), 1, b.size(), f) == b.size();
        if(f) std::fclose(f);
        GpuTiffRead r;
        r.fileName = path; r.zRange = {0, 1}; r.out = (void*)out;
        int refused = 0;
        e.clear();
        const auto s = asks(16*MiB, [&]{ refused = gpuReadTiff({r}, false, nullptr, 2, e); });
        check(made && refused && !e.empty() && s.empty(), "L5 a file that names " + std::to_string(rows) + " strips, " + (codec == COMPRESSION_LZW ? "LZW" : "uncompressed") + ", tables of " +
              std::to_string(count) + ": refused (" + e.substr(0, 80) + "), blocks of 16 MiB or more: " + text(s));
        unlink(path.c_str());
    }
    std::printf("%d checks, %d failed\n", total_, failures);
    return failures ? 1 : 0;
}
#endif
