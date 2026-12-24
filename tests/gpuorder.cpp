// The program's work queued before a GPU call comes first: nothing of the call's that reads or writes GPU memory may run while that work does, since it would
// overwrite an output that is still read, or write a file of data not computed yet, and no error would say so. Without a GPU: tests/fakecuda.cpp stands in for
// the driver and tests/fakenvcomp6.cpp for nvCOMP. In each call below the program's work ends only once the call has queued nothing more for a while; the
// stand-in counts what is queued on a stream that could run before that. Usage: gpuOrderTest <folder>; needs the environment that CMakeLists.txt gives its
// test. Each line is one way of a call into the GPU, with what goes that way: every codec (a write has no deflate), in strips and tiles, row-major and in MATLAB's layout
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "oldquestion.h"
#include "gpuwritetiff.h"
#include "tiffio.h"
typedef unsigned long long Ptr;
static int total_ = 0, failures = 0;
static void check(const bool ok, const std::string &what){
    total_++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    alarm(300);
}
static void endless(int){
    const char t[] = "FAIL the check after the last line above does not end\n";
    if(write(1, t, sizeof t - 1)){}
    _exit(1);
}
int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    hooks("");
    std::signal(SIGALRM, endless);
    alarm(300);
    void* lib = dlopen("libcuda.so.1", RTLD_NOW);
    auto fn = [&](const char* n){ return lib ? dlsym(lib, n) : nullptr; };
    const auto setFree = (void(*)(uint64_t))fn("fake_free");
    const auto hang = (void(*)(int))fn("fake_hang");
    const auto only = (void(*)(void*))fn("fake_only");
    const auto queued = (long(*)())fn("fake_queued"), early = (long(*)())fn("fake_early");
    const auto take = (int(*)(Ptr*, size_t))fn("cuMemAlloc_v2");
    const auto release = (int(*)(Ptr))fn("cuMemFree_v2");
    const auto newStream = (int(*)(void**, unsigned))fn("cuStreamCreate");
    const auto newEvent = (int(*)(void**, unsigned))fn("cuEventCreate");
    const auto record = (int(*)(void*, void*))fn("cuEventRecord");
    const auto follow = (int(*)(void*, void*, unsigned))fn("cuStreamWaitEvent");
    const auto wipe = (int(*)(Ptr, unsigned char, size_t, void*))fn("cuMemsetD8Async");
    const auto retain = (int(*)(void**, int))fn("cuDevicePrimaryCtxRetain");
    const auto setCtx = (int(*)(void*))fn("cuCtxSetCurrent");
    if(!early){ std::printf("FAIL the driver found is not the stand-in, which CMakeLists.txt puts first in this test's LD_LIBRARY_PATH\n"); return 1; }
    std::string why, e;
    if(!gpuReadTiffAvailable(why)){ std::printf("FAIL the stand-in driver was not taken: %s\n", why.c_str()); return 1; }
    void *ctx = nullptr, *callers = nullptr, *other = nullptr, *event = nullptr;
    retain(&ctx, 0);
    setCtx(ctx);
    newStream(&callers, 1);
    newStream(&other, 1);
    newEvent(&event, 0);
    const uint64_t MiB = 1 << 20, x = 1024, y = 512, z = 32, bytes = x*y*z*2, ease = 6144*MiB;
    const char* names[] = {"none", "lzw", "zstd", "deflate"};
    const int codecs[] = {COMPRESSION_NONE, COMPRESSION_LZW, COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE};
    std::vector<uint16_t> v(x*y*z);
    for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/3 + i%13)*2654435761u >> 18);
    std::vector<uint16_t> flipped(v.size());
    for(uint64_t s = 0; s < z; s++) for(uint64_t r = 0; r < y; r++) for(uint64_t c = 0; c < x; c++) flipped[s*x*y + c*y + r] = v[s*x*y + r*x + c];
    // (from: a zstd file whose strips are written again with 8 bytes after them, which libtiff takes and nvCOMP does not)
    auto file = [&](const std::string &name, const int codec, const uint32_t tile, const std::string &from = ""){
        const std::string path = dir + "/gpuorder_" + name + ".tif";
        TIFF *const t = TIFFOpen(path.c_str(), "w"), *const f = from.empty() ? nullptr : TIFFOpen(from.c_str(), "r");
        bool ok = t && (from.empty() || f);
        std::vector<uint16_t> one(tile*tile);
        std::vector<uint8_t> raw(4*MiB);
        for(uint64_t s = 0; ok && s < z; s++){
            uint16_t* const slice = v.data() + s*x*y;
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)x); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(t, TIFFTAG_COMPRESSION, codec); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            if(tile){
                TIFFSetField(t, TIFFTAG_TILEWIDTH, tile); TIFFSetField(t, TIFFTAG_TILELENGTH, tile);
                for(uint32_t r = 0, n = 0; r < y; r += tile) for(uint32_t q = 0; q < x; q += tile, n++){
                    for(uint32_t j = 0; j < tile; j++) std::memcpy(&one[j*tile], slice + (r + j)*x + q, tile*2);
                    ok = TIFFWriteEncodedTile(t, n, one.data(), (tmsize_t)one.size()*2) >= 0 && ok;
                }
            }
            else{
                TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 32);
                for(uint32_t r = 0; r < y/32; r++){
                    if(!f){ ok = TIFFWriteEncodedStrip(t, r, slice + r*32*x, (tmsize_t)(32*x*2)) >= 0 && ok; continue; }
                    const tmsize_t n = TIFFReadRawStrip(f, r, raw.data(), (tmsize_t)raw.size() - 8);
                    ok = n > 0 && TIFFWriteRawStrip(t, r, raw.data(), n + 8) >= 0 && ok;
                }
            }
            ok = TIFFWriteDirectory(t) && ok;
            if(f) TIFFReadDirectory(f);
        }
        if(t) TIFFClose(t);
        if(f) TIFFClose(f);
        if(!ok){ std::printf("FAIL no file\n"); std::exit(1); }
        return path;
    };
    std::string strips[4], tiles[4];
    for(int k = 0; k < 4; k++){ strips[k] = file(names[k], codecs[k], 0); tiles[k] = file(std::string(names[k]) + "_tiles", codecs[k], 128); }
    const std::string odd = file("odd", COMPRESSION_ZSTD, 0, strips[2]), written = dir + "/gpuorder_written.tif";
    Ptr out = 0, block = 0;
    setFree(ease);
    if(take(&out, 2*bytes) || take(&block, 256*MiB)){ std::printf("FAIL no output\n"); return 1; }
    // One call behind the program's work on its stream, or on the other one, which its stream waits for. What is wrong with it: no text where nothing is
    std::string wrong;
    long most = 0;
    auto behind = [&](const std::string &what, auto call, const bool elsewhere = false){
        only(elsewhere ? other : callers);
        hang(1);
        wipe(out, 0xab, 2*bytes, elsewhere ? other : callers);
        if(elsewhere){ record(event, other); follow(callers, event, 0); }
        queued();
        early();
        std::atomic<bool> back{false}, over{false};
        std::atomic<long> all{0};
        std::thread t([&]{
            int quiet = 0;
            for(int i = 0; i < 1000 && !back && quiet < 15 && (all || i < 250); i++){
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
                const long n = queued();
                all += n;
                quiet = n || !all ? 0 : quiet + 1;
            }
            over = true;
            hang(0);
        });
        e.clear();
        const std::string bad = call();
        const bool waited = over;
        const long n = early();
        back = true;
        t.join();
        only(nullptr);
        most = std::max<long>(most, all + queued());
        if(!bad.empty() || !waited || n)
            wrong += " " + what + (n ? ", " + std::to_string(n) + " PIECES OF WORK THAT DO NOT WAIT" : "") + (waited ? "" : ", BACK BEFORE THE PROGRAM'S WORK ENDED") + (bad.empty() ? "" : ", " + bad.substr(0, 200)) + ";";
    };
    auto said = [&](const char* what){ check(wrong.empty() && most, std::string(what) + (most ? "" : ": NOTHING QUEUED") + (wrong.empty() ? "" : ". WRONG:" + wrong)); wrong.clear(); most = 0; };
    auto read = [&](const std::vector<GpuTiffRead> &reads, const bool flip, GpuTiffScratch* s) -> std::string {
        if(askedRead(reads, flip, callers, 2, e, s)) return "an error: " + e;
        const std::vector<uint16_t> &want = flip ? flipped : v;
        uint64_t at = 0;
        for(const GpuTiffRead &r : reads){
            const uint64_t from = r.zRange.empty() ? 0 : r.zRange[0], n = r.zRange.empty() ? z : r.zRange[1] - r.zRange[0];
            if(std::memcmp((void*)(out + at), want.data() + from*x*y, n*x*y*2)) return "WRONG VALUES";
            at += n*x*y*2;
        }
        return "";
    };
    auto whole = [&](const std::string &path){ return std::vector<GpuTiffRead>{GpuTiffRead{path, {}, (void*)(uintptr_t)out}}; };
    // (every file with so many MiB free, 0 for plenty, and what is lent: 0 nothing, 1 a block that the read asked for as it said that it is short, 2 memory
    // that the caller keeps)
    auto each = [&](const uint64_t mb, const int lent, const bool elsewhere = false){
        for(int k = 0; k < 4; k++) for(const bool tile : {false, true}) for(const bool flip : {false, true}){
            const std::vector<GpuTiffRead> r = whole(tile ? tiles[k] : strips[k]);
            GpuTiffScratch s;
            setFree(ease);
            if(askedRead(r, flip, callers, 2, e)) wrong += " a first read: " + e.substr(0, 200) + ";";
            gpuReleaseTiffBuffers();
            if(mb) setFree(mb*MiB);
            if(lent == 1){
                GpuTiffScratch asks;
                asks.askShort = true;
                if(!askedRead(r, flip, callers, 2, e, &asks) || !asks.isShort) continue;
                s.bytes = std::min<uint64_t>(256*MiB, asks.needed);
                s.nothingCached = s.fillBlock = true;
            }
            if(lent == 2) s.bytes = 256*MiB;
            if(lent) s.base = (void*)(uintptr_t)block;
            behind(std::string(names[k]) + (tile ? " tiles" : " strips") + (flip ? " flipped" : ""), [&]{ return read(r, flip, lent ? &s : nullptr); }, elsewhere);
        }
    };
    setenv("CPPTIFF_GPU_TEST_NO_CPU", "1", 1);
    each(0, 0);
    said("O1 a read with plenty of memory");
    setenv("CPPTIFF_GPU_PART_MAX_MB", "8", 1);
    each(0, 0);
    said("O2 a read in several parts");
    unsetenv("CPPTIFF_GPU_PART_MAX_MB");
    for(const uint64_t mb : {20, 60}) each(mb, 0);
    said("O3 a read short of memory: in small parts, or decoded by the CPU and copied");
    hooks("shortread:0,lzwborrows:0");
    for(const uint64_t mb : {20, 60}) each(mb, 0);
    said("O4 one whose small parts the GPU decodes");
    for(const uint64_t mb : {6, 20, 60}) each(mb, 1);
    said("O5 a read in a block, its strips in pieces through a small pinned buffer");
    hooks("");
    each(0, 2);
    said("O6 a read in memory that is lent always");
    each(0, 0, true);
    said("O7 a read whose stream waits for the program's work on another one, as that of a batch does for each output's");
    for(const bool flip : {false, true}){
        std::vector<GpuTiffRead> two{GpuTiffRead{strips[2], {3, 17}, (void*)(uintptr_t)out}, GpuTiffRead{tiles[1], {}, (void*)(uintptr_t)(out + 14*x*y*2)}};
        for(const uint64_t mb : {0, 60}){
            gpuReleaseTiffBuffers();
            setFree(mb ? mb*MiB : ease);
            behind(std::string("a zstd and an LZW file") + (flip ? " flipped" : "") + (mb ? ", short" : ""), [&]{ return read(two, flip, nullptr); });
        }
    }
    said("O8 a read of two files");
    unsetenv("CPPTIFF_GPU_TEST_NO_CPU");
    setFree(ease);
    for(const bool flip : {false, true}) behind(flip ? "flipped" : "row-major", [&]{ return read(whole(odd), flip, nullptr); });
    said("O9 a file that the GPU cannot decompress, read on the CPU and copied");
    // (what a write writes is not looked at: the stand-in gathers nothing)
    auto writes = [&](const uint64_t mb, const bool lent){
        for(const char* codec : {"none", "lzw", "zstd"}) for(const uint64_t tile : {0, 128}) for(const bool flip : {false, true}){
            gpuReleaseTiffBuffers();
            setFree(mb ? mb*MiB : ease);
            GpuTiffScratch s;
            s.base = (void*)(uintptr_t)block;
            s.bytes = 256*MiB;
            // (tiles are written by the CPU, from a copy, and so are strips that it compresses: the stand-in for nvCOMP has no compressor)
            if(tile || codec[0] == 'z') unsetenv("CPPTIFF_GPU_TEST_NO_CPU"); else setenv("CPPTIFF_GPU_TEST_NO_CPU", "1", 1);
            behind(std::string(codec) + (tile ? " tiles" : " strips") + (flip ? " flipped" : ""), [&]{
                return gpuWriteTiff(written.c_str(), (void*)(uintptr_t)out, x, y, z, 16, 1, 1, codec, "w", flip, tile, callers, 2, e, lent ? &s : nullptr) ? "an error: " + e : std::string();
            });
        }
    };
    writes(0, false);
    said("O10 a write with plenty of memory");
    setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
    writes(0, false);
    said("O11 a write in several parts");
    unsetenv("CPPTIFF_GPU_WRITE_PART_MB");
    writes(60, false);
    said("O12 a write short of memory");
    writes(0, true);
    said("O13 a write in memory that is lent");
    // A call that fails before it has queued a part (no memory at all) leaves nothing behind on the library's streams: the next one, on a stream with nothing on
    // it, ends while the first program's work still runs. (It waited for that work, and failed at the time limit, and so did every call until that work ended)
    setenv("CPPTIFF_GPU_TEST_NO_CPU", "1", 1);
    setenv("CPPTIFF_GPU_TIMEOUT", "0.5", 1);
    for(const bool write : {false, true}){
        auto call = [&](void* s, const bool flip){
            e.clear();
            return write ? gpuWriteTiff(written.c_str(), (void*)(uintptr_t)out, x, y, z, 16, 1, 1, "none", "w", flip, 0, s, 2, e) : askedRead(whole(strips[1]), flip, s, 2, e);
        };
        setFree(ease);
        gpuReleaseTiffBuffers();
        if(call(other, true)) wrong += " a first call: " + e.substr(0, 200) + ";";
        gpuReleaseTiffBuffers();
        only(callers);
        hang(1);
        wipe(out, 0xab, 2*bytes, callers);
        setFree(0);
        // (the program's work ends by itself after 10 s, for a call that would wait for it without a limit)
        std::atomic<bool> back{false}, over{false};
        std::thread t([&]{ for(int i = 0; i < 2500 && !back; i++) std::this_thread::sleep_for(std::chrono::milliseconds(4)); over = !back; hang(0); });
        setenv("CPPTIFF_GPU_STRICT", "1", 1);
        if(!call(callers, true) || e.find("Not enough GPU memory") == std::string::npos) wrong += " THE CALL DID NOT FAIL FOR WANT OF MEMORY: " + e.substr(0, 200) + ";";
        setenv("CPPTIFF_GPU_STRICT", "0", 1);
        setFree(ease);
        const int failed = call(other, true);
        const bool waited = over;
        back = true;
        t.join();
        if(waited) wrong += " THESE CALLS WAITED FOR THE FIRST PROGRAM'S WORK;";
        if(failed) wrong += " THE NEXT CALL FAILED: " + e.substr(0, 200) + ";";
        else if(!write && std::memcmp((void*)out, flipped.data(), bytes)) wrong += " THE NEXT CALL READ WRONG VALUES;";
        only(nullptr);
        check(wrong.empty(), std::string("O14 a ") + (write ? "write" : "read") + " that fails before it queued anything leaves the next one, on an idle stream, nothing to wait for" + (wrong.empty() ? "" : ". WRONG:" + wrong));
        wrong.clear();
    }
    unsetenv("CPPTIFF_GPU_TIMEOUT");
    unsetenv("CPPTIFF_GPU_TEST_NO_CPU");
    for(int k = 0; k < 4; k++){ unlink(strips[k].c_str()); unlink(tiles[k].c_str()); }
    unlink(odd.c_str());
    unlink(written.c_str());
    setFree(ease);
    release(block);
    release(out);
    check(toldShort > 0, "reads were told that they are short of memory: " + std::to_string(toldShort.load()));
    std::printf("%d of %d GPU order checks passed\n", total_ - failures, total_);
    return failures ? 1 : 0;
}
