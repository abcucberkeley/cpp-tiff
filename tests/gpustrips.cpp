// Slices whose last strip has fewer rows than the others, stored with those rows or with all the rows of the others, read without a
// GPU: tests/fakecuda.cpp stands in for the driver and tests/fakenvcomp6.cpp for nvCOMP. Usage: gpuStripsTest <folder>; needs the
// environment that CMakeLists.txt gives its test.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "gpu/gpucommon.h"
#include "tiffio.h"

// (whole: a slice's last strip is stored with rps rows; sized: zstd's frames say their size, which libtiff's do not)
enum Kind { Smooth, Noise, Constant, Dense };
struct Stack { int compression; uint64_t x, y, z, rps; Kind kind; bool whole = false, sized = false; uint64_t samples = 1; bool planar = false, predicted = false; };
static int total = 0, failures = 0;
static void check(const bool ok, const std::string &what, const std::string &err = {}){
    total++;
    failures += !ok;
    if(!ok) std::printf("FAIL %s %s\n", what.c_str(), err.c_str());
}
static std::string nameOf(const Stack &s){
    const char* const codec = s.compression == COMPRESSION_ZSTD ? (s.sized ? "zstd with sizes" : "zstd") : s.compression == COMPRESSION_LZW ? "LZW" : "deflate";
    const char* const kinds[] = {"smooth", "noise", "constant", "dear to decode"};
    return std::string(codec)+", "+kinds[s.kind]+", "+std::to_string(s.x)+" x "+std::to_string(s.y)+" x "+std::to_string(s.z)+", "+std::to_string(s.rps)+" rows a strip, "+
           std::to_string(s.samples)+" samples"+(s.planar ? " in planes" : "")+(s.predicted ? ", predictor" : "")+(s.whole ? ", the last strip with all its rows" : "");
}
static uint16_t value(const Stack &s, const uint64_t z, const uint64_t y, const uint64_t x, const uint64_t c){
    if(s.kind == Constant) return 1234;
    const uint64_t i = ((z*977 + y)*s.x + x)*s.samples + c;
    if(s.kind == Smooth) return (uint16_t)(i/9 % 700 + y*3 + z*100 + i*i % 7);
    uint64_t v = (i + 1)*0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30))*0xBF58476D1CE4E5B9ull;
    return s.kind == Dense ? (uint16_t)((v >> 40 & 3) ? x % 50 + z : v >> 44 & 255) : (uint16_t)(v >> 40);
}
static void tags(TIFF* t, const Stack &s, const uint64_t rows){
    TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)s.x);
    TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)rows);
    TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, (uint16_t)16);
    TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)s.samples);
    TIFFSetField(t, TIFFTAG_COMPRESSION, s.compression);
    if(s.predicted) TIFFSetField(t, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
    TIFFSetField(t, TIFFTAG_PHOTOMETRIC, s.samples == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
    TIFFSetField(t, TIFFTAG_PLANARCONFIG, s.planar ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
    TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)s.rps);
}
// The strips encoded by libtiff in slices of all the rows stored, then put as they are in slices of the image's rows
static bool writeStack(const std::string &path, const Stack &s){
    const std::string all = path+".all.tif";
    const uint64_t strips = (s.y + s.rps - 1)/s.rps, rows = s.whole ? strips*s.rps : s.y, planes = s.planar ? s.samples : 1, per = s.planar ? 1 : s.samples;
    TIFF* t = TIFFOpen(all.c_str(), "w");
    bool ok = t != nullptr;
    for(uint64_t z = 0; ok && z < s.z; z++){
        tags(t, s, rows);
        for(uint64_t p = 0; p < planes; p++) for(uint64_t k = 0; ok && k < strips; k++){
            std::vector<uint16_t> v;
            for(uint64_t r = k*s.rps; r < std::min(rows, (k + 1)*s.rps); r++) for(uint64_t x = 0; x < s.x; x++) for(uint64_t c = 0; c < per; c++) v.push_back(value(s, z, r, x, s.planar ? p : c));
            ok = TIFFWriteEncodedStrip(t, (uint32_t)(p*strips + k), v.data(), (tmsize_t)(v.size()*2)) == (tmsize_t)(v.size()*2);
        }
        ok = ok && TIFFWriteDirectory(t);
    }
    if(t) TIFFClose(t);
    TIFF* const in = ok ? TIFFOpen(all.c_str(), "r") : nullptr;
    TIFF* const out = in ? TIFFOpen(path.c_str(), "w") : nullptr;
    ok = out != nullptr;
    for(uint64_t z = 0; ok && z < s.z; z++){
        ok = TIFFSetDirectory(in, (tdir_t)z);
        tags(out, s, s.y);
        for(uint64_t k = 0; ok && k < planes*strips; k++){
            std::vector<uint8_t> raw((size_t)TIFFGetStrileByteCount(in, (uint32_t)k));
            ok = TIFFReadRawStrip(in, (uint32_t)k, raw.data(), (tmsize_t)raw.size()) == (tmsize_t)raw.size();
            if(ok && s.sized){
                // (libtiff's frame header: 4 bytes of magic number, a descriptor with no size, the window. The size put in, in 4 bytes)
                const uint64_t j = k % strips, n = (std::min(rows, (j + 1)*s.rps) - j*s.rps)*s.x*per*2;
                ok = raw.size() > 6 && raw[4] == 0;
                raw[4] = 0x80;
                const uint8_t size[4] = {(uint8_t)n, (uint8_t)(n >> 8), (uint8_t)(n >> 16), (uint8_t)(n >> 24)};
                raw.insert(raw.begin() + 6, size, size + 4);
            }
            ok = ok && TIFFWriteRawStrip(out, (uint32_t)k, raw.data(), (tmsize_t)raw.size()) == (tmsize_t)raw.size();
        }
        ok = ok && TIFFWriteDirectory(out);
    }
    if(in) TIFFClose(in);
    if(out) TIFFClose(out);
    std::remove(all.c_str());
    return ok;
}

int main(int argc, char** argv){
    if(argc < 2) return 2;
    const std::string dir = argv[1];
    void* const nv = dlopen(std::getenv("CPPTIFF_NVCOMP_LIBRARY"), RTLD_NOW);
    void* const cu = dlopen("libcuda.so.1", RTLD_NOW);
    if(!nv || !cu){ std::printf("FAIL no stand-ins\n"); return 1; }
    const auto result = (void (*)(long, long, size_t, size_t, size_t, int, long))dlsym(nv, "fake_result");
    const auto strays = (long (*)())dlsym(cu, "fake_strays");
    const auto refuse = (void (*)(long, long))dlsym(cu, "fake_refuse");
    const auto alloc = (int (*)(unsigned long long*, size_t))dlsym(cu, "cuMemAlloc_v2");
    const auto pinnedSize = (uint64_t (*)(int))dlsym(cu, "fake_pinnedsize");
    const auto pinnedFreed = (uint64_t (*)())dlsym(cu, "fake_pinnedfreed");
    const auto freeMem = (int (*)(unsigned long long))dlsym(cu, "cuMemFree_v2");
    std::string why;
    if(!result || !strays || !refuse || !alloc || !freeMem || !pinnedSize || !pinnedFreed || !gpuReadTiffAvailable(why)){ std::printf("FAIL no stand-ins %s\n", why.c_str()); return 1; }
    const auto has = [](const std::string &s, const std::string &part){ return s.find(part) != std::string::npos; };
    // (reads files at once into memory of 0x33; whether all are right, the error, and the profile's line)
    std::string err, line;
    const auto read = [&](const std::vector<std::pair<std::string, Stack>> &files, const bool flip, const bool lend, const bool noCpu){
        std::vector<unsigned long long> out(files.size());
        std::vector<GpuTiffRead> reads;
        for(size_t i = 0; i < files.size(); i++){
            const Stack &s = files[i].second;
            const size_t bytes = s.x*s.y*s.z*s.samples*2;
            if(alloc(&out[i], bytes)) return false;
            std::memset((void*)out[i], 0x33, bytes);
            reads.push_back(GpuTiffRead{files[i].first, {}, (void*)out[i]});
        }
        unsigned long long block = 0;
        GpuTiffScratch scratch;
        if(lend){
            scratch.bytes = (uint64_t)64 << 20;
            if(alloc(&block, scratch.bytes)) return false;
            scratch.base = (void*)block;
        }
        setenv("CPPTIFF_GPU_TEST_NO_CPU", noCpu ? "1" : "0", 1);
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        const std::string log = dir+"/profile.txt";
        std::fflush(stderr);
        const int was = dup(2);
        err.clear();
        line.clear();
        bool ok = was >= 0 && std::freopen(log.c_str(), "w", stderr) && !gpuReadTiff(reads, flip, nullptr, 2, err, lend ? &scratch : nullptr);
        std::fflush(stderr);
        dup2(was, 2);
        close(was);
        if(FILE* f = std::fopen(log.c_str(), "r")){ char b[4096]; for(size_t n; (n = std::fread(b, 1, sizeof b, f)); ) line.append(b, n); std::fclose(f); }
        for(size_t i = 0; i < files.size(); i++){
            const Stack &s = files[i].second;
            const uint16_t* const v = (const uint16_t*)out[i];
            for(uint64_t z = 0; ok && z < s.z; z++) for(uint64_t y = 0; ok && y < s.y; y++) for(uint64_t x = 0; x < s.x; x++) for(uint64_t c = 0; c < s.samples; c++)
                ok = ok && v[flip ? y + (x + (c + z*s.samples)*s.x)*s.y : ((z*s.y + y)*s.x + x)*s.samples + c] == value(s, z, y, x, c);
            freeMem(out[i]);
        }
        if(block) freeMem(block);
        return ok;
    };
    // (all of it decoded on the GPU)
    const auto onGpu = [&](){ return has(line, " 0.0 MB decoded on the host; 0 read on the CPU"); };

    std::vector<Stack> stacks;
    for(const int codec : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE, COMPRESSION_LZW}) for(const bool sized : {false, true}) for(const bool whole : {false, true}){
        if(sized && codec != COMPRESSION_ZSTD) continue;
        for(const Kind kind : {Smooth, Noise, Constant}){
            stacks.push_back({codec, 512, 356, 3, 256, kind, whole, sized});      // (100 KiB in 256)
            stacks.push_back({codec, 512, 257, 3, 256, kind, whole, sized});      // (a row in 256)
        }
        stacks.push_back({codec, 512, 1324, 2, 1024, Noise, whole, sized});       // (300 KiB in 1 MiB)
        stacks.push_back({codec, 16, 5, 3, 4, Noise, whole, sized});              // (a row of 16 pixels)
        stacks.push_back({codec, 317, 150, 5, 37, Smooth, whole, sized, 1, false, true});
        stacks.push_back({codec, 211, 100, 3, 48, Smooth, whole, sized, 3});
        stacks.push_back({codec, 211, 100, 3, 48, Smooth, whole, sized, 3, true, true});
        // (one strip a slice, of more rows than it has: the image's rows alone, by libtiff too)
        if(!whole) stacks.push_back({codec, 317, 150, 3, 4294967295u, Smooth, false, sized});
    }
    std::vector<std::pair<std::string, Stack>> files;
    for(const Stack &s : stacks){
        files.push_back({dir+"/"+std::to_string(files.size())+".tif", s});
        if(!writeStack(files.back().first, s)) check(false, "could not write "+nameOf(s));
    }
    long outside = strays();
    result(-1, -1, 0, 0, 0, 0, -1);
    for(const char* part : {"64", "1"}){
        setenv("CPPTIFF_GPU_PART_MAX_MB", part, 1);
        for(const auto &f : files) for(const bool flip : {false, true}) for(const bool lend : {false, true}){
            if(lend && flip == (part[0] == '1')) continue;
            const bool ok = read({f}, flip, lend, true);
            check(ok && onGpu(), nameOf(f.second)+(flip ? ", flipped" : "")+(lend ? ", borrowed" : "")+", parts of "+part+" MiB: "+(ok ? "right, but not all on the GPU" : ""), err);
        }
        // (all of them in one call)
        for(const bool flip : {false, true}) check(read(files, flip, false, true) && onGpu(), std::string("all files at once, parts of ")+part+" MiB", err);
    }
    // (short of GPU memory: the buffers of exactly the bytes needed, on whichever way)
    for(const auto &f : files){
        gpuReleaseTiffBuffers();
        outside += strays();
        refuse(f.second.x*f.second.y*f.second.z*f.second.samples*2 >= (1u << 20) ? 1 : 0, 1);
        const bool ok = read({f}, false, false, true);
        refuse(0, 0);
        const long out = strays();
        check(ok && !out, nameOf(f.second)+", buffers of the bytes asked, "+std::to_string(out)+" accesses outside them", err);
        // (and with every strip decoded on the host, as such a read may)
        setenv("CPPTIFF_GPU_TEST_FAIL", "shortread:3", 1);
        for(const bool flip : {false, true}){
            const bool right = read({f}, flip, false, true);
            check(right && has(line, "(0.0 MB decoded), 0.0 MB for the GPU's LZW decoder"), nameOf(f.second)+(flip ? ", flipped" : "")+", decoded on the host", err);
        }
        unsetenv("CPPTIFF_GPU_TEST_FAIL");
    }
    gpuReleaseTiffBuffers();
    // (a read short of GPU memory whose strips are decoded on the host, slices of a whole strip and one row: it pins what the image's rows
    // take, as for LZW, whose strips get no more room, and makes no buffer anew. More would hold memory for nothing in one part, and less
    // in parts of 2 MiB, whose strips would be counted bigger than they are)
    for(const char* part : {"64", "2"}){
        setenv("CPPTIFF_GPU_PART_MAX_MB", part, 1);
        setenv("CPPTIFF_GPU_TEST_FAIL", "shortread:3", 1);
        std::string asLzw;
        for(const int codec : {COMPRESSION_LZW, COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE}) for(const bool whole : {false, true}){
            const Stack s{codec, 512, 257, 24, 256, Smooth, whole};
            const std::string path = dir+"/pinned.tif";
            if(!writeStack(path, s)){ check(false, "could not write "+nameOf(s)); continue; }
            gpuReleaseTiffBuffers();
            const uint64_t freed = pinnedFreed();
            const bool ok = read({{path, s}}, false, false, true);
            std::vector<uint64_t> sizes;
            for(int i = 0; const uint64_t n = pinnedSize(i); i++) sizes.push_back(n);
            std::sort(sizes.begin(), sizes.end());
            std::string pinned;
            for(const uint64_t n : sizes) pinned += std::to_string(n)+" ";
            if(asLzw.empty()) asLzw = pinned;
            check(ok && pinned == asLzw && pinnedFreed() == freed, nameOf(s)+", parts of "+part+" MiB: pinned "+pinned+"bytes, as LZW "+asLzw+", freed "+std::to_string(pinnedFreed() - freed), err);
            std::remove(path.c_str());
        }
        unsetenv("CPPTIFF_GPU_TEST_FAIL");
    }
    gpuReleaseTiffBuffers();
    // (the size reported of a short last strip: from the image's rows to the whole strip it is taken, outside of them the file is read on the CPU)
    setenv("CPPTIFF_GPU_PART_MAX_MB", "64", 1);
    for(const int codec : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE}) for(const bool whole : {false, true}){
        const Stack s{codec, 512, 356, 3, 256, Smooth, whole};
        const std::string path = dir+"/size.tif";
        if(!writeStack(path, s)){ check(false, "could not write "+nameOf(s)); continue; }
        const size_t least = 100*1024, room = 256*1024;
        for(const size_t size : {least - 1, least, room, room + 1}){
            // (deflate's own check is of the bytes of the size reported)
            const bool right = size == (whole ? room : least) || (codec == COMPRESSION_ZSTD && size >= least && size <= room);
            result(0, 3, 0, 0, size, 0, -1);
            const bool ok = read({{path, s}}, false, false, false);
            check(ok && has(line, right ? "; 0 read on the CPU" : "; 1 read on the CPU"), nameOf(s)+", a reported size of "+std::to_string(size), err);
            // (the strip before it has to be whole)
            result(0, 2, 0, 0, size, 0, -1);
            const bool all = read({{path, s}}, false, false, false);
            check(all && has(line, size == room ? "; 0 read on the CPU" : "; 1 read on the CPU"), nameOf(s)+", a reported size of a whole strip of "+std::to_string(size), err);
        }
        result(-1, -1, 0, 0, 0, 0, -1);
        std::remove(path.c_str());
    }
    gpuReleaseTiffBuffers();
    unsetenv("CPPTIFF_GPU_PART_MAX_MB");
    // (slices of a whole strip and one row, whose strips' room is twice the image's rows, 100 MiB, with parts of 64 MiB. Cut by the image's rows, two of
    // them hold it all, and it goes in one where that has room; else cut by the strips' room, in four. The next read goes in as many, from the buffers
    // that the first one left)
    {
        const auto setFree = (void (*)(uint64_t))dlsym(cu, "fake_free");
        const auto allocs = (long (*)())dlsym(cu, "fake_allocs");
        const Stack s{COMPRESSION_ADOBE_DEFLATE, 512, 513, 200, 512, Smooth};
        const std::string path = dir+"/rows.tif";
        const uint64_t MiB = 1 << 20, image = s.x*s.y*s.z*2;
        if(!setFree || !allocs || !writeStack(path, s)) check(false, "could not write "+nameOf(s));
        else for(const bool room : {true, false}){
            setFree(6144*MiB);
            gpuReleaseTiffBuffers();
            for(const char* const which : {"the first read", "the next read"}){
                // (free beside the output: at the first read. The next one has what that left)
                if(which[4] == 'f') setFree(image + (room ? 500 : 340)*MiB);
                allocs();
                const bool ok = read({{path, s}}, false, false, true);
                const long made = allocs() - 1;
                const size_t in = line.find(" reads in ");
                const int parts = in == std::string::npos ? 0 : std::atoi(line.c_str() + in + 10);
                const std::string got = std::to_string(parts)+" parts, "+std::to_string(made)+" buffers made";
                check(ok && onGpu() && parts == (room ? 1 : 4) && (made > 0) == (which[4] == 'f'), nameOf(s)+(room ? ", room for parts cut by the image's rows, " : ", less room, ")+which+": "+got, err);
            }
        }
        if(setFree) setFree(6144*MiB);
        std::remove(path.c_str());
    }
    // (a zstd file of that kind, 200 MiB of image, whose need of working memory is estimated for each kind of strip. Read with 100 MiB more free than its
    // buffers take, it goes in one part, though the free memory cuts it into two: by the need of both kinds one has room)
    {
        const auto setFree = (void (*)(uint64_t))dlsym(cu, "fake_free");
        const auto used = (uint64_t (*)())dlsym(cu, "fake_used");
        const Stack s{COMPRESSION_ZSTD, 512, 513, 400, 512, Dense};
        const std::string path = dir+"/kinds.tif";
        const uint64_t MiB = 1 << 20, image = s.x*s.y*s.z*2;
        uint64_t takes = 0;
        if(!setFree || !used || !writeStack(path, s)) check(false, "could not write "+nameOf(s));
        else for(const char* const which : {"room for all", "100 MiB more than its buffers"}){
            gpuReleaseTiffBuffers();
            setFree(takes ? image + takes + 100*MiB : 6144*MiB);
            const uint64_t before = used();
            const bool ok = read({{path, s}}, false, false, true);
            if(!takes) takes = used() - before;
            check(ok && onGpu() && has(line, " reads in 1 parts") && has(line, " counted"), nameOf(s)+", "+which+": "+line, err);
        }
        if(setFree) setFree(6144*MiB);
        std::remove(path.c_str());
    }
    outside += strays();
    check(!outside, std::to_string(outside)+" accesses outside the memory allocated");
    for(const auto &f : files) std::remove(f.first.c_str());
    std::printf("%d of %d checks failed\n", failures, total);
    return failures != 0;
}
