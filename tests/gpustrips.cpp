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
struct Stack { int compression; uint64_t x, y, z, rps; Kind kind; bool whole = false, sized = false; uint64_t samples = 1; bool planar = false, predicted = false, big = false, few = false; };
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
           std::to_string(s.samples)+" samples"+(s.planar ? " in planes" : "")+(s.predicted ? ", predictor" : "")+(s.big ? ", big-endian" : "")+(s.whole ? ", the last strip with all its rows" : "");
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
    TIFF* t = TIFFOpen(all.c_str(), s.big ? "wb" : "w");
    bool ok = t != nullptr;
    for(uint64_t z = 0; ok && z < s.z; z++){
        tags(t, s, rows);
        for(uint64_t p = 0; p < planes; p++) for(uint64_t k = 0; ok && k < strips; k++){
            std::vector<uint16_t> v;
            for(uint64_t r = k*s.rps; r < std::min(rows, (k + 1)*s.rps); r++) for(uint64_t x = 0; x < s.x; x++) for(uint64_t c = 0; c < per; c++) v.push_back(value(s, z, r, x, s.planar ? p : c));
            // (few: a last strip of half of its bytes)
            if(s.few && z == 77 && k + 1 == strips) v.resize(v.size()/2);
            ok = TIFFWriteEncodedStrip(t, (uint32_t)(p*strips + k), v.data(), (tmsize_t)(v.size()*2)) == (tmsize_t)(v.size()*2);
        }
        ok = ok && TIFFWriteDirectory(t);
    }
    if(t) TIFFClose(t);
    TIFF* const in = ok ? TIFFOpen(all.c_str(), "r") : nullptr;
    TIFF* const out = in ? TIFFOpen(path.c_str(), s.big ? "wb" : "w") : nullptr;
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
        // (with CPPTIFF_GPU_STRICT=1, where the host decodes none of them for want of memory)
        setenv("CPPTIFF_GPU_STRICT", "1", 1);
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
        setenv("CPPTIFF_GPU_STRICT", "0", 1);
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
        setenv("CPPTIFF_GPU_STRICT", "1", 1);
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
        setenv("CPPTIFF_GPU_STRICT", "0", 1);
        if(setFree) setFree(6144*MiB);
        std::remove(path.c_str());
    }
    // (such files read with little free memory: the host decodes the short last strips, 1 KiB each, into the image's rows, and the read goes in the parts, and
    // with the buffers, of a file without them. Every read of a loop goes that way, also after another file's, and makes no buffer after the first)
    {
        const auto setFree = (void (*)(uint64_t))dlsym(cu, "fake_free");
        const auto allocs = (long (*)())dlsym(cu, "fake_allocs");
        const uint64_t MiB = 1 << 20;
        const auto host = [&](){ const size_t at = line.find(" MB decoded on the host"); return at == std::string::npos ? -1.0 : std::atof(line.c_str() + line.rfind(' ', at - 1) + 1); };
        const auto parts = [&](){ const size_t at = line.find(" reads in "); return at == std::string::npos ? 0 : std::atoi(line.c_str() + at + 10); };
        std::vector<Stack> kinds;
        for(const int codec : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE}) for(const bool whole : {false, true}){
            kinds.push_back({codec, 512, 513, 120, 512, Smooth, whole});
            kinds.push_back({codec, 512, 513, 120, 512, Smooth, whole, false, 1, false, true});
            Stack big{codec, 512, 513, 120, 512, Smooth, whole};
            big.big = true;
            kinds.push_back(big);
        }
        kinds.push_back({COMPRESSION_ZSTD, 512, 513, 120, 512, Smooth, false, true});
        for(const Stack &s : kinds){
            const std::string path = dir+"/tails.tif";
            const uint64_t image = s.x*s.y*s.z*2;
            const double tails = (double)(s.x*s.z*2)/1e6;
            const auto some = [&](){ return host() > tails - 0.051 && host() < tails + 0.051 && has(line, "; 0 read on the CPU"); };
            if(!setFree || !allocs || !writeStack(path, s)){ check(false, "could not write "+nameOf(s)); continue; }
            for(const bool flip : {false, true}){
                // (from the second round on also memory that another program gave back since the library last asked)
                setFree(6144*MiB);
                gpuReleaseTiffBuffers();
                bool ok = read({{path, s}}, flip, false, true);
                check(ok && onGpu(), nameOf(s)+(flip ? ", flipped" : "")+", plenty of memory: "+line, err);
                gpuReleaseTiffBuffers();
                setFree(image + 700*MiB);
                for(int i = 0; i < 4; i++){
                    allocs();
                    const uint64_t gone = pinnedFreed();
                    ok = read({{path, s}}, flip, false, true);
                    const long made = allocs() - 1;
                    check(ok && some() && parts() == 1 && (made > 0) == (i == 0) && (!i || pinnedFreed() == gone), nameOf(s)+(flip ? ", flipped" : "")+", little memory, read "+std::to_string(i + 1)+", "+std::to_string(parts())+" parts, "+std::to_string(made)+" buffers made: "+line, err);
                }
            }
            // (memory that another program gave back since the library last asked: the figure it kept is not believed)
            setFree(6144*MiB);
            const bool again = read({{path, s}}, false, false, true);
            check(again && onGpu(), nameOf(s)+", plenty of memory after little: "+line, err);
            // (just enough for plenty before the library holds any of it: so it is with what the library holds)
            gpuReleaseTiffBuffers();
            setFree(image + 2100*MiB);
            for(int i = 0; i < 3; i++){
                const bool same = read({{path, s}}, false, false, true);
                check(same && onGpu(), nameOf(s)+", just plenty of memory, read "+std::to_string(i + 1)+": "+line, err);
            }
            gpuReleaseTiffBuffers();
            setFree(image + 700*MiB);
            // (with CPPTIFF_GPU_STRICT=1 nothing goes to the host for want of memory)
            setenv("CPPTIFF_GPU_STRICT", "1", 1);
            const bool ok = read({{path, s}}, false, false, true);
            check(ok && onGpu(), nameOf(s)+", little memory, strict: "+line, err);
            setenv("CPPTIFF_GPU_STRICT", "0", 1);
            std::remove(path.c_str());
        }
        // (strips of 128 rows, too much for two threads: the GPU's, as with plenty of memory)
        {
            const Stack s{COMPRESSION_ADOBE_DEFLATE, 512, 640, 120, 512, Smooth};
            const std::string path = dir+"/many.tif";
            gpuReleaseTiffBuffers();
            setFree(s.x*s.y*s.z*2 + 340*MiB);
            check(writeStack(path, s) && read({{path, s}}, false, false, true) && onGpu(), nameOf(s)+", little memory: "+line, err);
            std::remove(path.c_str());
        }
        // (the parts, the buffers and the way of a file without them: with strips that hardly shrink, whose part stages more than one of strips decoded by the
        // host may; and with next to no memory, where the read goes by the CPU, in MATLAB's layout too)
        for(const int codec : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE}) for(const uint64_t beside : {(uint64_t)900, (uint64_t)24}) for(const bool flip : {false, true}){
            std::string said[2];
            for(const bool tail : {false, true}){
                const Stack s{codec, 512, 512 + (uint64_t)tail, 220, 512, beside == 24 ? Smooth : Noise};
                const std::string path = dir+"/like.tif";
                setFree(6144*MiB);
                gpuReleaseTiffBuffers();
                setFree(s.x*s.y*s.z*2 + beside*MiB);
                allocs();
                const uint64_t gone = pinnedFreed();
                // (twice: what a read leaves is the next one's)
                const bool ok = writeStack(path, s) && read({{path, s}}, flip, false, true) && read({{path, s}}, flip, false, true);
                const char* const way = has(line, "strips decoded on the host and placed") ? "by the CPU" : has(line, "one part at a time") ? "one at a time" : has(line, "two parts at a time") ? "two at a time" : "as with room";
                said[tail] = std::to_string(parts())+" parts, "+std::to_string(allocs() - 2)+" buffers, "+(pinnedFreed() == gone ? "no" : "some")+" pinned memory let go, "+way;
                check(ok, nameOf(s)+(flip ? ", flipped" : "")+", "+std::to_string(beside)+" MiB: "+said[tail], err);
                std::remove(path.c_str());
            }
            if(std::getenv("SAYALL")) std::printf("like: codec %d, %d MiB, flip %d: %s | %s\n", codec, (int)beside, (int)flip, said[0].c_str(), said[1].c_str());
            check(said[0] == said[1], "a file with short last strips and little memory, codec "+std::to_string(codec)+", "+std::to_string(beside)+" MiB"+(flip ? ", flipped" : "")+": "+said[1]+", without them "+said[0]);
        }
        // (one of them damaged: right or not as where the GPU has it to decode, and the error's text that of a read whose strips the host decodes. The GPU's
        // says besides that what the process holds there cannot be relied on, where nvCOMP was given the strip: here it never is)
        for(const int codec : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE}) for(const bool whole : {false, true}) for(const int where : {0, 1, 2, 3}){
            Stack s{codec, 512, 513, 120, 512, Smooth, whole};
            // (3: a sound stream of too few bytes)
            s.few = where == 3;
            const std::string path = dir+"/bad.tif";
            uint64_t at = 0, n = 0;
            bool ok = writeStack(path, s);
            if(TIFF* const t = ok ? TIFFOpen(path.c_str(), "r") : nullptr){
                ok = TIFFSetDirectory(t, 77);
                at = TIFFGetStrileOffset(t, 1); n = TIFFGetStrileByteCount(t, 1);
                TIFFClose(t);
            }
            if(s.few){}
            else if(FILE* const f = ok && n ? std::fopen(path.c_str(), "r+b") : nullptr){
                // (its first byte, one in the middle, its last)
                const long to = (long)(at + (where == 0 ? 0 : where == 1 ? n/2 : n - 1));
                std::fseek(f, to, SEEK_SET);
                const int b = std::fgetc(f);
                std::fseek(f, to, SEEK_SET);
                std::fputc(b ^ 0x55, f);
                std::fclose(f);
            }
            else ok = false;
            // (by the GPU, by the host, with little memory)
            bool right[3] = {false, false, false};
            std::string errs[3];
            for(const int way : {2, 1, 0}){
                gpuReleaseTiffBuffers();
                setFree(way == 2 ? s.x*s.y*s.z*2 + 700*MiB : 6144*MiB);
                if(way == 1) setenv("CPPTIFF_GPU_TEST_FAIL", "shortread:3", 1);
                right[way] = read({{path, s}}, false, false, false);
                unsetenv("CPPTIFF_GPU_TEST_FAIL");
                errs[way] = err;
            }
            std::string all;
            for(int way = 0; way < 3; way++) all += std::string(way ? "; " : " ")+(way == 0 ? "GPU" : way == 1 ? "host" : "little memory")+(right[way] ? " right" : " not right")+" \""+errs[way].substr(errs[way].find("could") == std::string::npos ? 0 : errs[way].find("could"))+"\"";
            check(ok && right[0] == right[2] && right[1] == right[2] && errs[1] == errs[2], nameOf(s)+", damaged at "+std::to_string(where)+":"+all);
            if(std::getenv("SAYALL")) std::printf("damaged: %s at %d:%s\n", nameOf(s).c_str(), where, all.c_str());
            std::remove(path.c_str());
        }
        setFree(6144*MiB);
    }
    outside += strays();
    check(!outside, std::to_string(outside)+" accesses outside the memory allocated");
    for(const auto &f : files) std::remove(f.first.c_str());
    std::printf("%d of %d checks failed\n", failures, total);
    return failures != 0;
}
