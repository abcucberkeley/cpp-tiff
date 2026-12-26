// GPU reads (gpureadtiff.h) against the CPU reader (readTiffParallelInfo), byte for byte: every sample size, in
// both byte orders; uncompressed, LZW, zstd and deflate strips, with the horizontal predictor and without; strips
// of one, seven and all rows; tiles, ragged ones too; chunky and planar color; ImageJ stacks; slice ranges and
// single slices; both layouts; batches of reads of several files in one call; and damaged and crafted files: deflate
// strips (their data, their Adler-32), zstd strips (their frames' structure, checked before nvCOMP is given them), byte
// counts and offsets past the end of the file (a BigTIFF's near 2^64, a classic TIFF's of 4 GB), an ImageJ stack's
// offset near 2^64, each failing as the CPU read fails (or read as the CPU reads it) and writing nothing it should
// not; a failure in a later part of a read (nothing written into the output after the call returns); a batch of 1,100
// files with 16 threads under a limit of 512 open files. Without nvCOMP, zstd and deflate strips are decoded on the host
// (in strict mode such a read fails). Apart (capture): reads and writes beside CUDA graph captures (captureChecks).
// Exits with 77, which ctest shows as skipped, and a message when this machine has no NVIDIA GPU or driver.
// Usage: gpuTest <scratch folder> [damaged | sound | big | capture]   (damaged: only the damaged and crafted files;
// sound: everything but those, for a GPU that others work on too, since a damaged file can leave a GPU's decoder unusable;
// big: also a strip that decodes to almost 4 GB, which needs 10 GB of GPU memory and 20 GB of host memory; capture: only
// the checks beside CUDA graph captures, see captureChecks; any other word is an error, and nothing is read).
// With CPPTIFF_TEST_SOUND=1 it runs as with sound where no mode is given: how ctest leaves those files out
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#include "gpu/cudaapi.h"
#include "gpu/kernels_ptx.h"
#include "outputchecks.h"
#pragma GCC visibility push(hidden)
#define ZSTDWORK_NAMESPACE cpptiff_forecast
#include "gpu/zstdwork.h"
#pragma GCC visibility pop
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "tiffio.h"
#define ZSTD_STATIC_LINKING_ONLY
#include "zstd.h"

using namespace ctcuda;

static const Api* A = nullptr;
static int total = 0, failures = 0;

// An environment variable set, or unset with value nullptr (Windows has no setenv)
static void setEnv(const char* name, const char* value){
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if(value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

static void ck(CUresult r, const char* what){
    if(r){ std::fprintf(stderr, "%s: %s\n", what, errorText(A, r).c_str()); std::exit(2); }
}

// A stack written with libtiff, its data row-major (z, y, x, c) in the host's byte order
struct Spec {
    uint64_t x, y, z, spp, bits;
    uint16_t fmt, comp, predictor;
    uint32_t rps, tile;
    bool planar, bigEndian;
};

// One directory of a stack: the slice's data row-major (y, x, c) in the host's byte order
static bool writeDir(TIFF* tif, const Spec &s, const uint8_t* src){
    const uint64_t es = s.bits/8;
    std::vector<uint8_t> plane;
    {
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)s.x);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)s.y);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)s.bits);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)s.spp);
        TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, s.fmt);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, s.comp);
        if(s.predictor != PREDICTOR_NONE) TIFFSetField(tif, TIFFTAG_PREDICTOR, s.predictor);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, s.spp >= 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
        if(s.spp == 4){ const uint16_t extra = EXTRASAMPLE_UNASSALPHA; TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, 1, &extra); }
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, s.planar ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
        // (planar: each color's plane on its own, from the chunky data)
        const uint64_t planes = s.planar ? s.spp : 1, ppx = s.planar ? 1 : s.spp;
        for(uint64_t p = 0; p < planes; p++){
            const uint8_t* img = src;
            if(s.planar){
                plane.resize(s.x*s.y*es);
                for(uint64_t i = 0; i < s.x*s.y; i++) std::memcpy(&plane[i*es], src + (i*s.spp + p)*es, es);
                img = plane.data();
            }
            if(s.tile){
                if(p == 0){ TIFFSetField(tif, TIFFTAG_TILEWIDTH, s.tile); TIFFSetField(tif, TIFFTAG_TILELENGTH, s.tile); }
                std::vector<uint8_t> t((uint64_t)s.tile*s.tile*ppx*es, 0);
                const uint64_t across = (s.x + s.tile - 1)/s.tile, down = (s.y + s.tile - 1)/s.tile;
                for(uint64_t ty = 0; ty < down; ty++)
                    for(uint64_t tx = 0; tx < across; tx++){
                        std::fill(t.begin(), t.end(), 0);
                        for(uint64_t r = 0; r < s.tile && ty*s.tile + r < s.y; r++){
                            const uint64_t cols = std::min<uint64_t>(s.tile, s.x - tx*s.tile);
                            std::memcpy(&t[r*s.tile*ppx*es], img + ((ty*s.tile + r)*s.x + tx*s.tile)*ppx*es, cols*ppx*es);
                        }
                        if(TIFFWriteEncodedTile(tif, (uint32_t)(p*across*down + ty*across + tx), t.data(), (tmsize_t)t.size()) < 0)
                            return false;
                    }
            }
            else{
                if(p == 0) TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, s.rps);
                const uint64_t strips = (s.y + s.rps - 1)/s.rps;
                for(uint64_t i = 0; i < strips; i++){
                    const uint64_t rows = std::min<uint64_t>(s.rps, s.y - i*s.rps);
                    if(TIFFWriteEncodedStrip(tif, (uint32_t)(p*strips + i), (void*)(img + i*s.rps*s.x*ppx*es),
                                             (tmsize_t)(rows*s.x*ppx*es)) < 0)
                        return false;
                }
            }
        }
        if(!TIFFWriteDirectory(tif)) return false;
    }
    return true;
}

static bool writeStack(const std::string &path, const Spec &s, const std::vector<uint8_t> &data){
    TIFF* tif = TIFFOpen(path.c_str(), s.bigEndian ? "w8b" : "w8l");
    if(!tif) return false;
    const uint64_t slice = s.x*s.y*s.spp*(s.bits/8);
    bool ok = true;
    for(uint64_t k = 0; k < s.z && ok; k++) ok = writeDir(tif, s, data.data() + k*slice);
    TIFFClose(tif);
    return ok;
}

// A file whose slices have y rows and whose last strips are stored with all their rows: the strips of s's slices, which have only whole
// strips, put as they are into slices of y rows
static bool writeStoredWhole(const std::string &path, const Spec &s, const std::vector<uint8_t> &data, const uint64_t y){
    const std::string all = path+".all.tif";
    if(!writeStack(all, s, data)) return false;
    TIFF* const in = TIFFOpen(all.c_str(), "r");
    TIFF* const out = TIFFOpen(path.c_str(), "w8l");
    bool ok = in && out;
    for(uint64_t z = 0; ok && z < s.z; z++){
        ok = TIFFSetDirectory(in, (tdir_t)z);
        TIFFSetField(out, TIFFTAG_IMAGEWIDTH, (uint32_t)s.x);
        TIFFSetField(out, TIFFTAG_IMAGELENGTH, (uint32_t)y);
        TIFFSetField(out, TIFFTAG_BITSPERSAMPLE, (uint16_t)s.bits);
        TIFFSetField(out, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)s.spp);
        TIFFSetField(out, TIFFTAG_SAMPLEFORMAT, s.fmt);
        TIFFSetField(out, TIFFTAG_COMPRESSION, s.comp);
        if(s.predictor != PREDICTOR_NONE) TIFFSetField(out, TIFFTAG_PREDICTOR, s.predictor);
        TIFFSetField(out, TIFFTAG_PHOTOMETRIC, s.spp == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
        TIFFSetField(out, TIFFTAG_PLANARCONFIG, s.planar ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
        TIFFSetField(out, TIFFTAG_ROWSPERSTRIP, s.rps);
        for(uint32_t k = 0; ok && k < TIFFNumberOfStrips(in); k++){
            std::vector<uint8_t> raw((size_t)TIFFGetStrileByteCount(in, k));
            ok = TIFFReadRawStrip(in, k, raw.data(), (tmsize_t)raw.size()) == (tmsize_t)raw.size() &&
                 TIFFWriteRawStrip(out, k, raw.data(), (tmsize_t)raw.size()) == (tmsize_t)raw.size();
        }
        ok = ok && TIFFWriteDirectory(out);
    }
    if(in) TIFFClose(in);
    if(out) TIFFClose(out);
    std::remove(all.c_str());
    return ok;
}

// A stack of directories unlike each other: one slice for each spec, its data from make
static bool writeMixed(const std::string &path, const std::vector<Spec> &specs, const std::function<std::vector<uint8_t>(const Spec&)> &make){
    TIFF* tif = TIFFOpen(path.c_str(), "w8l");
    if(!tif) return false;
    bool ok = true;
    for(const Spec &s : specs){
        Spec one = s;
        one.z = 1;
        const std::vector<uint8_t> d = make(one);
        ok = ok && writeDir(tif, one, d.data());
    }
    TIFFClose(tif);
    return ok;
}

// An ImageJ stack: one directory, the slices back to back after it (the layout of tests/roundtrip.cpp's
// writeImageJTiff)
static void put16(std::vector<uint8_t> &v, uint16_t s, bool be){
    if(be){ v.push_back((uint8_t)(s >> 8)); v.push_back((uint8_t)s); } else { v.push_back((uint8_t)s); v.push_back((uint8_t)(s >> 8)); }
}
static void put32(std::vector<uint8_t> &v, uint32_t l, bool be){
    if(be) for(int i = 3; i >= 0; i--) v.push_back((uint8_t)(l >> (8*i)));
    else for(int i = 0; i < 4; i++) v.push_back((uint8_t)(l >> (8*i)));
}
static bool writeImageJ(const std::string &path, const std::vector<uint8_t> &data, uint64_t x, uint64_t y, uint64_t z,
                        uint64_t spp, uint64_t bits, bool be){
    const uint64_t es = bits/8;
    std::string desc = "ImageJ=1.11a\nimages=" + std::to_string(z) + "\nslices=" + std::to_string(z) + "\n";
    desc.push_back('\0');
    if(desc.size() % 2) desc.push_back('\0');
    const uint32_t nEntries = 11, auxOff = 8 + 2 + nEntries*12 + 4, bpsLen = spp > 1 ? (uint32_t)(spp*2) : 0;
    const uint32_t descOff = auxOff + bpsLen;
    uint32_t pixOff = descOff + (uint32_t)desc.size();
    pixOff += pixOff % 2;
    std::vector<uint8_t> v;
    v.push_back(be ? 'M' : 'I'); v.push_back(be ? 'M' : 'I');
    put16(v, 42, be); put32(v, 8, be); put16(v, (uint16_t)nEntries, be);
    auto entry = [&](uint16_t tag, uint16_t typ, uint32_t cnt){ put16(v, tag, be); put16(v, typ, be); put32(v, cnt, be); };
    auto shortVal = [&](uint16_t s){ put16(v, s, be); v.push_back(0); v.push_back(0); };
    entry(256, 3, 1); shortVal((uint16_t)x);
    entry(257, 3, 1); shortVal((uint16_t)y);
    entry(258, 3, (uint32_t)spp); if(spp == 1) shortVal((uint16_t)bits); else put32(v, auxOff, be);
    entry(259, 3, 1); shortVal(1);
    entry(262, 3, 1); shortVal(spp == 3 ? 2 : 1);
    entry(270, 2, (uint32_t)desc.size()); put32(v, descOff, be);
    entry(273, 4, 1); put32(v, pixOff, be);
    entry(277, 3, 1); shortVal((uint16_t)spp);
    entry(278, 3, 1); shortVal((uint16_t)y);
    entry(279, 4, 1); put32(v, (uint32_t)(x*y*spp*es), be);
    entry(284, 3, 1); shortVal(1);
    put32(v, 0, be);
    if(spp > 1) for(uint64_t i = 0; i < spp; i++) put16(v, (uint16_t)bits, be);
    v.insert(v.end(), desc.begin(), desc.end());
    while(v.size() < pixOff) v.push_back(0);
    for(uint64_t i = 0; i < x*y*z*spp; i++)
        for(uint64_t b = 0; b < es; b++) v.push_back(data[i*es + (be ? es - 1 - b : b)]);
    FILE* fp = std::fopen(path.c_str(), "wb");
    if(!fp) return false;
    const bool ok = std::fwrite(v.data(), 1, v.size(), fp) == v.size();
    return std::fclose(fp) == 0 && ok;
}

// After the device's primary context is reset (as MATLAB's reset(gpuDevice) and cudaDeviceReset reset it): the context
// made current again, and GPU memory filled with 0x5a, which takes the addresses the freed buffers had (bufs, freed by
// unchanged()). unchanged: whether every byte of it is still 0x5a.
static std::vector<CUdeviceptr> resetAndFill(CUdevice dev, CUcontext &ctx, uint64_t each, int n){
    ck(A->cuDevicePrimaryCtxReset(dev), "cuDevicePrimaryCtxReset");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    std::vector<CUdeviceptr> bufs;
    for(int i = 0; i < n; i++){
        CUdeviceptr p = 0;
        if(A->cuMemAlloc(&p, each)) break;
        ck(A->cuMemsetD8Async(p, 0x5a, each, nullptr), "cuMemsetD8Async");
        bufs.push_back(p);
    }
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    return bufs;
}
static bool unchanged(std::vector<CUdeviceptr> &bufs, uint64_t each){
    bool same = true;
    std::vector<uint8_t> h(each);
    for(CUdeviceptr p : bufs){
        ck(A->cuMemcpyDtoHAsync(h.data(), p, each, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        for(uint8_t b : h) if(b != 0x5a){ same = false; break; }
        A->cuMemFree(p);
    }
    bufs.clear();
    return same;
}

// ---- Damaged and crafted files

static std::vector<uint8_t> readFile(const std::string &path){
    std::vector<uint8_t> v;
    FILE* fp = std::fopen(path.c_str(), "rb");
    if(!fp) return v;
    std::fseek(fp, 0, SEEK_END);
    const long n = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    v.resize(n > 0 ? (size_t)n : 0);
    if(n > 0 && std::fread(v.data(), 1, v.size(), fp) != v.size()) v.clear();
    std::fclose(fp);
    return v;
}
static bool writeFile(const std::string &path, const std::vector<uint8_t> &v){
    FILE* fp = std::fopen(path.c_str(), "wb");
    if(!fp) return false;
    const bool ok = std::fwrite(v.data(), 1, v.size(), fp) == v.size();
    return std::fclose(fp) == 0 && ok;
}
static uint64_t getLE(const std::vector<uint8_t> &v, uint64_t at, int n){
    uint64_t r = 0;
    for(int i = 0; i < n; i++) r |= (uint64_t)v[at + i] << (8*i);
    return r;
}
static void putLE(std::vector<uint8_t> &v, uint64_t at, uint64_t x, int n){
    for(int i = 0; i < n; i++) v[at + i] = (uint8_t)(x >> (8*i));
}
// Value idx of tag in directory dir of a little-endian TIFF or BigTIFF set to value: in place when its type holds it,
// otherwise the tag's values written again at the end of the file as LONG8 (BigTIFF) or LONG (classic)
static bool patchTag(const std::string &path, uint64_t dir, uint16_t tag, uint64_t idx, uint64_t value){
    std::vector<uint8_t> v = readFile(path);
    if(v.size() < 16 || v[0] != 'I' || v[1] != 'I') return false;
    const bool big = getLE(v, 2, 2) == 43;
    const int cw = big ? 8 : 2, ew = big ? 20 : 12, ow = big ? 8 : 4;
    uint64_t ifd = getLE(v, big ? 8 : 4, ow);
    for(uint64_t d = 0; d < dir; d++){
        const uint64_t n = getLE(v, ifd, cw);
        ifd = getLE(v, ifd + cw + n*ew, ow);
        if(!ifd) return false;
    }
    const uint64_t n = getLE(v, ifd, cw);
    for(uint64_t e = 0; e < n; e++){
        const uint64_t at = ifd + cw + e*ew;
        if(getLE(v, at, 2) != tag) continue;
        const uint16_t type = (uint16_t)getLE(v, at + 2, 2);
        const uint64_t count = getLE(v, at + 4, big ? 8 : 4);
        const int tw = type == 3 ? 2 : type == 4 ? 4 : type == 16 ? 8 : 0;
        if(!tw || idx >= count) return false;
        const uint64_t valAt = at + 4 + (big ? 8 : 4);
        const bool inl = count*tw <= (uint64_t)ow;
        const uint64_t data = inl ? valAt : getLE(v, valAt, ow);
        if(tw == 8 || value >> (8*tw) == 0){
            putLE(v, data + idx*tw, value, tw);
            return writeFile(path, v);
        }
        const int nw = big ? 8 : 4;
        if(!big && value >> 32) return false;
        std::vector<uint64_t> vals(count);
        for(uint64_t i = 0; i < count; i++) vals[i] = getLE(v, data + i*tw, tw);
        vals[idx] = value;
        putLE(v, at + 2, big ? 16 : 4, 2);
        if(count*nw <= (uint64_t)ow){
            for(uint64_t i = 0; i < count; i++) putLE(v, valAt + i*nw, vals[i], nw);
        }
        else{
            while(v.size() % 8) v.push_back(0);
            const uint64_t end = v.size();
            v.resize(end + count*nw);
            for(uint64_t i = 0; i < count; i++) putLE(v, end + i*nw, vals[i], nw);
            putLE(v, valAt, end, ow);
        }
        return writeFile(path, v);
    }
    return false;
}

// A GPU read that must fail (CPPTIFF_GPU_TEST_NO_CPU unset: a read that goes to the CPU reader fails with its error), whose
// message must hold want, and that writes nothing into its output after it returns (the output is compared with itself
// half a second later)
static void mustFail(const std::string &path, const std::vector<uint64_t> &range, uint64_t bytes, const std::string &want,
                     const std::string &label){
    total++;
    CUdeviceptr d = 0;
    ck(A->cuMemAlloc(&d, std::max<uint64_t>(bytes, 1)), "cuMemAlloc");
    ck(A->cuMemsetD8Async(d, 0xab, std::max<uint64_t>(bytes, 1), nullptr), "cuMemsetD8Async");
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    std::string err;
    const uint8_t r = gpuReadTiff({GpuTiffRead{path, range, (void*)(uintptr_t)d}}, false, nullptr, 4, err);
    std::vector<uint8_t> h1(bytes), h2(bytes);
    ck(A->cuMemcpyDtoHAsync(h1.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    ck(A->cuMemcpyDtoHAsync(h2.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    A->cuMemFree(d);
    if(!r){ std::printf("FAIL  %s: the GPU read did not fail\n", label.c_str()); failures++; }
    else if(err.find(want) == std::string::npos){ std::printf("FAIL  %s: the error is \"%s\", not \"%s\"\n", label.c_str(), err.c_str(), want.c_str()); failures++; }
    else if(h1 != h2){ std::printf("FAIL  %s: the output changed after the read returned\n", label.c_str()); failures++; }
    else std::printf("ok    %s: %s\n", label.c_str(), err.c_str());
}

// A stack of zstd strips (s: 16-bit gray, strips of s.rps rows) whose frames carry a content checksum (XXH64), as
// libtiff and cpp-tiff do not write them; damage(slice, strip, frame) may change a frame before it is written
static bool writeZstdChecksummed(const std::string &path, const Spec &s, const std::vector<uint8_t> &data,
                                 const std::function<void(uint64_t, uint32_t, std::vector<uint8_t>&)> &damage){
    TIFF* tif = TIFFOpen(path.c_str(), "w8l");
    if(!tif) return false;
    ZSTD_CCtx* cc = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 1);
    bool ok = true;
    const uint64_t row = s.x*2, strips = (s.y + s.rps - 1)/s.rps;
    for(uint64_t k = 0; k < s.z && ok; k++){
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)s.x);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)s.y);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)16);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, s.rps);
        for(uint32_t i = 0; i < strips && ok; i++){
            const uint64_t rows = std::min<uint64_t>(s.rps, s.y - i*s.rps);
            const uint8_t* src = data.data() + k*s.y*row + (uint64_t)i*s.rps*row;
            std::vector<uint8_t> f(ZSTD_compressBound(rows*row));
            const size_t n = ZSTD_compress2(cc, f.data(), f.size(), src, rows*row);
            ok = !ZSTD_isError(n);
            f.resize(ok ? n : 0);
            if(ok) damage(k, i, f);
            ok = ok && TIFFWriteRawStrip(tif, i, f.data(), (tmsize_t)f.size()) == (tmsize_t)f.size();
        }
        ok = ok && TIFFWriteDirectory(tif);
    }
    ZSTD_freeCCtx(cc);
    TIFFClose(tif);
    return ok;
}

// 512 x 512 x z values of 16 bits, a strip a slice, compressed by zstd at level 19, whose sequences are then many and
// short, as levels 16 to 22 make them of noisy or dithered data: nvCOMP decodes such strips with more temporary memory than
// it names from their sizes alone. colours: 3-byte values drawn from so many (0: a ramp with noise; -1: a slower ramp with
// noise in strips of 4 MiB, 512 x 4096, which take 6.3 times the decoded bytes, where nvCOMP names 3.05). storedBlocks:
// slice 1 in blocks of 512 bytes only stored instead, which take little of it
static bool writeShortMatches(const std::string &path, const uint32_t z, const int colours, const bool storedBlocks = false){
    const uint32_t x = 512, y = colours == -1 ? 4096 : 512;
    const size_t bytes = (size_t)x*y*2;
    std::mt19937 rng(7);
    std::vector<uint8_t> v(bytes), f(ZSTD_compressBound(bytes));
    std::vector<uint32_t> colour((size_t)std::max(colours, 0));
    for(uint32_t &c : colour) c = rng();
    TIFF* tif = TIFFOpen(path.c_str(), "w8l");
    bool ok = tif != nullptr;
    for(uint32_t k = 0; k < z && ok; k++){
        uint32_t c = 0;
        for(size_t i = 0; i < bytes; i++){
            if(colours > 0){
                if(i % 3 == 0) c = colour[rng() % colour.size()];
                v[i] = (uint8_t)(c >> (8*(i % 3)));
            }
            else{
                if(i % 2 == 0) c = colours == -1 ? (uint32_t)((i/2)/20 + (rng() & 15)) : (uint32_t)((k*(uint64_t)x*y + i/2)/7 % 3000 + (rng() & 7));
                v[i] = (uint8_t)(c >> (8*(i % 2)));
            }
        }
        if(storedBlocks && k == 1){
            // (magic number, one segment with a size of 4 bytes, the size, the blocks)
            f = {0x28, 0xB5, 0x2F, 0xFD, 0xA0, (uint8_t)bytes, (uint8_t)(bytes >> 8), (uint8_t)(bytes >> 16), (uint8_t)(bytes >> 24)};
            for(size_t at = 0; at < bytes; at += 512){
                const uint32_t h = (512u << 3) | (at + 512 == bytes ? 1u : 0u);
                for(int b = 0; b < 3; b++) f.push_back((uint8_t)(h >> (8*b)));
                f.insert(f.end(), v.begin() + (long)at, v.begin() + (long)at + 512);
            }
        }
        else{
            f.resize(ZSTD_compressBound(bytes));
            ZSTD_CCtx* const cc = ZSTD_createCCtx();
            ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, 19);
            const size_t n = ZSTD_compress2(cc, f.data(), f.size(), v.data(), bytes);
            ZSTD_freeCCtx(cc);
            ok = !ZSTD_isError(n);
            f.resize(ok ? n : 0);
        }
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, x);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, y);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)16);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, y);
        ok = ok && TIFFWriteRawStrip(tif, 0, f.data(), (tmsize_t)f.size()) == (tmsize_t)f.size() && TIFFWriteDirectory(tif);
    }
    if(tif) TIFFClose(tif);
    return ok;
}

// Where the first block header of a zstd frame is (after its frame header), or 0
static uint64_t zstdFirstBlock(const std::vector<uint8_t> &f, uint64_t at, uint64_t n){
    if(n < 6 || getLE(f, at, 4) != 0xFD2FB528u) return 0;
    const uint8_t fhd = f[at + 4];
    const int fcs = fhd >> 6, single = (fhd >> 5) & 1, did = fhd & 3;
    uint64_t q = 5 + (single ? 0 : 1) + (did == 0 ? 0 : did == 1 ? 1 : did == 2 ? 2 : 4);
    q += fcs == 0 ? (single ? 1 : 0) : fcs == 1 ? 2 : fcs == 2 ? 4 : 8;
    return q + 3 <= n ? at + q : 0;
}

// The reads read on the CPU (the reference) and on the GPU in one call, compared; then once more by the way of a read that finds too
// little GPU memory (its strips read or decoded by the CPU and placed from pinned memory: CPPTIFF_GPU_TEST_FAIL=shortread:3, which
// CPPTIFF_GPU_STRICT=1 does not take); prints a FAIL line. expectFail: the CPU read fails, and the GPU read must too.
static bool compare(const std::vector<std::string> &paths, const std::vector<std::vector<uint64_t>> &ranges, bool flip,
                    const std::string &label, bool expectFail = false, int threads = 4){
    total++;
    std::vector<std::vector<uint8_t>> cpu(paths.size());
    std::vector<uint64_t> bytes(paths.size());
    bool cpuFailed = false;
    for(size_t i = 0; i < paths.size(); i++){
        TiffInfo info;
        const uint8_t bad = getTiffInfo(paths[i].c_str(), info);
        if(bad == 1 || (bad && ranges[i].empty())){ cpuFailed = true; continue; }
        uint64_t z = info.z;
        if(ranges[i].size()) z = ranges[i].size() == 2 ? ranges[i][1] - ranges[i][0] : 1;
        bytes[i] = info.x*info.y*info.samples*(info.bits/8)*z;
        cpu[i].resize(bytes[i]);
        if(!readTiffParallelInfo(paths[i].c_str(), info, cpu[i].data(), flip ? 1 : 0, ranges[i])) cpuFailed = true;
    }
    if(cpuFailed != expectFail){
        std::printf("FAIL  %s: the CPU read %s\n", label.c_str(), cpuFailed ? "failed" : "did not fail");
        failures++;
        return false;
    }
    std::vector<CUdeviceptr> d(paths.size(), 0);
    std::vector<GpuTiffRead> reads;
    for(size_t i = 0; i < paths.size(); i++){
        ck(A->cuMemAlloc(&d[i], std::max<uint64_t>(bytes[i], 1)), "cuMemAlloc");
        ck(A->cuMemsetD8Async(d[i], 0xab, std::max<uint64_t>(bytes[i], 1), nullptr), "cuMemsetD8Async");
        reads.push_back(GpuTiffRead{paths[i], ranges[i], (void*)(uintptr_t)d[i]});
    }
    bool ok = true;
    for(const bool route : {false, true}){
        if(!ok) break;
        const char *strictWas = std::getenv("CPPTIFF_GPU_STRICT"), *hookWas = std::getenv("CPPTIFF_GPU_TEST_FAIL");
        const std::string strict = strictWas ? strictWas : "", hook = hookWas ? hookWas : "";
        const char* const way = route ? " (by the way of a read short of GPU memory)" : "";
        if(route){
            setEnv("CPPTIFF_GPU_STRICT", nullptr);
            setEnv("CPPTIFF_GPU_TEST_FAIL", (hook + (hook.empty() ? "" : ",") + "shortread:3").c_str());
            for(size_t i = 0; i < paths.size(); i++) ck(A->cuMemsetD8Async(d[i], 0xab, std::max<uint64_t>(bytes[i], 1), nullptr), "cuMemsetD8Async");
        }
        std::string err;
        const uint8_t r = gpuReadTiff(reads, flip, nullptr, threads, err);
        if(route){
            setEnv("CPPTIFF_GPU_STRICT", strictWas ? strict.c_str() : nullptr);
            setEnv("CPPTIFF_GPU_TEST_FAIL", hookWas ? hook.c_str() : nullptr);
        }
        ok = expectFail ? r != 0 : r == 0;
        if(!ok) std::printf("FAIL  %s: the GPU read%s %s%s\n", label.c_str(), way, r ? "failed: " : "did not fail", err.c_str());
        for(size_t i = 0; ok && !expectFail && i < paths.size(); i++){
            std::vector<uint8_t> gpu(bytes[i]);
            ck(A->cuMemcpyDtoHAsync(gpu.data(), d[i], bytes[i], nullptr), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            if(std::memcmp(gpu.data(), cpu[i].data(), bytes[i])){
                uint64_t at = 0;
                while(at < bytes[i] && gpu[at] == cpu[i][at]) at++;
                std::printf("FAIL  %s: read %zu%s differs from the CPU's at byte %llu of %llu\n", label.c_str(), i, way,
                            (unsigned long long)at, (unsigned long long)bytes[i]);
                ok = false;
            }
        }
    }
    for(CUdeviceptr p : d) A->cuMemFree(p);
    if(!ok){ failures++; return false; }
    return true;
}

// Whether the nvCOMP loaded runs on device 0 under this driver, as the library decides (a build for CUDA 13 needs
// compute capability 7.5 and a driver for CUDA 13): where it does not, the library reads and writes without it
static bool nvcompRunsHere(const Api* a){
    if(a->nvcompCudaVersion < 13000) return true;
    CUdevice d = 0;
    int major = 0, minor = 0;
    a->cuDeviceGet(&d, 0);
    a->cuDeviceGetAttribute(&major, 75, d);
    a->cuDeviceGetAttribute(&minor, 76, d);
    return major*10 + minor >= 75 && (a->driverVersion <= 0 || a->driverVersion/1000 >= (int)(a->nvcompCudaVersion/1000));
}

// ---- CUDA graph captures

// GPU reads and writes beside a CUDA graph capture (cudaapi.h's CaptureRelaxed, gpucommon.h's checkCallerStream).
// While a stream is captured in global mode, CUDA's default and PyTorch's, the driver refuses other threads in the
// default mode the calls it holds potentially unsafe (cuMemAlloc, cuMemFree, cuMemHostAlloc, cuEventQuery,
// cuStreamQuery, cuStreamSynchronize, ...) and invalidates the capture at each refusal; a thread whose own capture is
// open is refused them too. The library's calls run in relaxed mode, so that (K1) beside a global capture in another
// thread the library's first GPU calls (its context's setup, loading nvCOMP), a zstd read, a zstd write,
// gpuReleaseTiffBuffers, an LZW read on the legacy default stream, gpuReadTiffAvailable and gpuTiffNvcompVersion all
// work, the capture stays valid and its graph replays, and the calling thread's own mode is the default again after;
// (K2) so do an LZW write (compressed on the host), an uncompressed write on the legacy default stream, a flipXY zstd
// write, a tiled write (copied to the host on the caller's stream and waited for), a flipXY LZW read and, with nvCOMP,
// a file of zstd frames with content checksums (read on the CPU and copied on the caller's stream); (K3) beside a
// capture of a blocking stream, a read and a write given the legacy default stream, which CUDA lets nobody use then,
// fail before they queue anything, say so without "its work may still", and leave out untouched and the capture valid,
// while a read given a non-blocking stream works; (K4, K5) in the capturing thread itself (a thread-local capture, then
// a global one), a read and a write given the capturing stream fail in the same way, a read given another stream works,
// and after the capture a read on that stream works; (K6) gpuTiffRelaxCaptureMode and gpuTiffRestoreCaptureMode set the
// thread's mode and set it back. Each capture holds two memsets, one before and one after the calls; its graph is
// launched afterwards and must set both halves of a buffer. They run in a process of their own (gpuTest <dir> capture,
// the CTest entry gpucapture), before anything else of the library's, so that its first GPU call is made beside a
// capture. Their files: 1024 x 1024 x 32 of uint16 (64 MiB), strips of 64 rows, zstd and LZW.
static void captureChecks(const std::string &dir){
    if(!(A->cuThreadExchangeStreamCaptureMode && A->cuStreamIsCapturing && A->cuStreamBeginCapture && A->cuStreamEndCapture &&
         A->cuGraphInstantiate && A->cuGraphLaunch && A->cuGraphExecDestroy && A->cuGraphDestroy)){
        std::printf("(the driver lacks the stream capture functions: the capture checks are left out)\n");
        return;
    }
    const uint64_t X = 1024, Y = 1024, Z = 32, bytes = X*Y*Z*2;
    std::vector<uint8_t> data(bytes);
    for(uint64_t i = 0; i < X*Y*Z; i++){
        const uint16_t v = (uint16_t)((i/7) % 3000 + ((i*2654435761u) >> 28));
        std::memcpy(&data[2*i], &v, 2);
    }
    const Spec zs{X, Y, Z, 1, 16, 1, COMPRESSION_ZSTD, PREDICTOR_NONE, 64, 0, false, false};
    Spec ls = zs;
    ls.comp = COMPRESSION_LZW;
    const std::string pz = dir + "/gpu_capture_zstd.tif", pl = dir + "/gpu_capture_lzw.tif", pk = dir + "/gpu_capture_ck.tif";
    const std::string pw = dir + "/gpu_capture_w.tif";
    if(!writeStack(pz, zs, data) || !writeStack(pl, ls, data)){
        std::printf("FAIL  the capture checks' files could not be written\n");
        total++; failures++;
        return;
    }
    // (what the CPU reader reads, the reference)
    auto cpuRead = [](const std::string &p, bool flip){
        std::vector<uint8_t> v;
        TiffInfo info;
        if(getTiffInfo(p.c_str(), info)) return v;
        v.resize(info.x*info.y*info.samples*(info.bits/8)*info.z);
        if(!readTiffParallelInfo(p.c_str(), info, v.data(), flip ? 1 : 0, {})) v.clear();
        return v;
    };
    const std::vector<uint8_t> flipped = cpuRead(pl, true);
    auto mayRun = [](const std::string &e){
        return e.find("its work may still write into out") != std::string::npos || e.find("its work may still read the data") != std::string::npos;
    };
    auto isGpu = [](const std::string &e){ return e.rfind(CPPTIFF_GPU_ERROR_PREFIX, 0) == 0; };
    CUstream capNb = nullptr, capBl = nullptr, user = nullptr;
    ck(A->cuStreamCreate(&capNb, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
    ck(A->cuStreamCreate(&capBl, 0), "cuStreamCreate");
    ck(A->cuStreamCreate(&user, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
    const size_t half = 4096;
    CUdeviceptr gbuf = 0, src = 0, srcF = 0, d = 0, d2 = 0;
    ck(A->cuMemAlloc(&gbuf, 2*half), "cuMemAlloc");
    for(CUdeviceptr* p : {&src, &srcF, &d, &d2}) ck(A->cuMemAlloc(p, bytes), "cuMemAlloc");
    ck(A->cuMemcpyHtoDAsync(src, data.data(), bytes, user), "cuMemcpyHtoDAsync");
    ck(A->cuMemcpyHtoDAsync(srcF, flipped.data(), bytes, user), "cuMemcpyHtoDAsync");
    ck(A->cuStreamSynchronize(user), "cuStreamSynchronize");
    // (out set to a pattern, and whether it still holds it; whether it holds want)
    auto pattern = [&](CUdeviceptr p){
        ck(A->cuMemsetD8Async(p, 0xab, bytes, user), "cuMemsetD8Async");
        ck(A->cuStreamSynchronize(user), "cuStreamSynchronize");
    };
    auto untouched = [&](CUdeviceptr p){
        std::vector<uint8_t> b(bytes);
        ck(A->cuMemcpyDtoHAsync(b.data(), p, bytes, user), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(user), "cuStreamSynchronize");
        for(uint8_t v : b) if(v != 0xab) return false;
        return true;
    };
    auto holds = [&](CUdeviceptr p, const std::vector<uint8_t> &want){
        std::vector<uint8_t> b(bytes);
        ck(A->cuMemcpyDtoHAsync(b.data(), p, bytes, user), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(user), "cuStreamSynchronize");
        return b == want;
    };
    auto readInto = [&](const std::string &p, CUdeviceptr out, CUstream on, bool flip, std::string &e) -> std::string {
        return gpuReadTiff({GpuTiffRead{p, {}, (void*)(uintptr_t)out}}, flip, on, 4, e) ? e : std::string();
    };
    // (a write of data to pw: "" when it worked and the file reads back as the data (want: the CPU reader's, unflipped))
    auto writeFrom = [&](CUdeviceptr from, const char* comp, bool flip, uint64_t tile, CUstream on, std::string &e) -> std::string {
        std::remove(pw.c_str());
        return gpuWriteTiff(pw.c_str(), (const void*)(uintptr_t)from, X, Y, Z, 16, 1, 1, comp, "w", flip, tile, on, 4, e) ? e : std::string();
    };
    auto wrote = [&](){ return cpuRead(pw, false) == data; };
    // A capture of s in a mode (0 global, 1 thread-local) around body, which runs with the capture open: "" when the
    // capture ended valid and its graph, launched on another stream, set both halves; else why not
    auto capture = [&](CUstream s, int mode, const std::function<void()> &body) -> std::string {
        CUresult r = A->cuStreamBeginCapture(s, mode);
        if(r) return "cuStreamBeginCapture: " + errorText(A, r);
        r = A->cuMemsetD8Async(gbuf, 0x11, half, s);
        body();
        const CUresult r2 = A->cuMemsetD8Async(gbuf + half, 0x22, half, s);
        void* graph = nullptr;
        const CUresult re = A->cuStreamEndCapture(s, &graph);
        if(r || r2 || re){
            if(graph) A->cuGraphDestroy(graph);
            return "the capture did not stay valid (memsets: " + errorText(A, r) + ", " + errorText(A, r2) + "; cuStreamEndCapture: " + errorText(A, re) + ")";
        }
        void* exec = nullptr;
        std::vector<uint8_t> b(2*half, 9);
        CUresult q = A->cuGraphInstantiate(&exec, graph, 0);
        if(!q) q = A->cuMemsetD8Async(gbuf, 0, 2*half, user);
        if(!q) q = A->cuGraphLaunch(exec, user);
        if(!q) q = A->cuMemcpyDtoHAsync(b.data(), gbuf, 2*half, user);
        if(!q) q = A->cuStreamSynchronize(user);
        if(exec) A->cuGraphExecDestroy(exec);
        A->cuGraphDestroy(graph);
        if(q) return "the graph could not be launched: " + errorText(A, q);
        for(size_t i = 0; i < 2*half; i++) if(b[i] != (i < half ? 0x11 : 0x22)) return "the launched graph did not set its buffer";
        return "";
    };
    // (a call's result for the FAIL line)
    auto said = [](const std::string &e){ return e.empty() ? std::string("ok") : e; };
    auto report = [&](bool ok, const std::string &label, const std::string &detail){
        total++;
        if(ok) std::printf("ok    %s\n", label.c_str());
        else{ std::printf("FAIL  %s: %s\n", label.c_str(), detail.c_str()); failures++; }
    };
    // (K1) a global capture of a non-blocking stream here; in another thread, in the default mode: the library's first
    // GPU calls
    bool haveNv = false;
    {
        pattern(d);
        pattern(d2);
        std::string e1, ew, e2, avail, nvv;
        std::string m1, mw, m2;
        bool released = false, availOk = false;
        int modeAfter = -1;
        CUresult modeGot = 0;
        const std::string cap = capture(capNb, 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */, [&](){
            std::thread t([&](){
                m1 = readInto(pz, d, user, false, e1);
                mw = writeFrom(src, "zstd", false, 0, user, ew);
                gpuReleaseTiffBuffers();
                released = true;
                m2 = readInto(pl, d2, nullptr, false, e2);
                availOk = gpuReadTiffAvailable(avail);
                std::string why;
                haveNv = gpuTiffNvcompVersion(nvv, why);
                // (asked for by setting it to global, which it should be already)
                modeAfter = 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */;
                modeGot = A->cuThreadExchangeStreamCaptureMode(&modeAfter);
            });
            t.join();
        });
        const bool ok = cap.empty() && m1.empty() && mw.empty() && m2.empty() && released && availOk && !modeGot && modeAfter == 0 &&
                        holds(d, data) && holds(d2, data) && wrote();
        report(ok, "K1 beside a global capture in another thread: the library's first calls, a zstd read, a zstd write, gpuReleaseTiffBuffers, "
                   "an LZW read on the legacy default stream, gpuReadTiffAvailable and gpuTiffNvcompVersion (" + (haveNv ? "nvCOMP " + nvv : std::string("no nvCOMP")) +
                   ") work; the capture is valid and its graph replays; the thread's mode is global after",
               (cap.empty() ? std::string("the capture is valid") : cap) + "; read: " + said(m1) + "; write: " + said(mw) + "; read on the legacy stream: " +
               said(m2) + "; available: " + (availOk ? "yes" : avail) + "; the thread's mode after: " + std::to_string(modeAfter) + " (0 expected)");
    }
    // (with nvCOMP: a file of zstd frames with content checksums, which the GPU path reads on the CPU and copies on the
    // caller's stream)
    const bool haveCk = haveNv && writeZstdChecksummed(pk, zs, data, [](uint64_t, uint32_t, std::vector<uint8_t>&){});
    if(haveNv && !haveCk){ std::printf("FAIL  the checksummed file could not be written\n"); total++; failures++; }
    // (K2) the same capture; in another thread: writes and reads of the other kinds
    {
        pattern(d);
        pattern(d2);
        std::string e[8];
        std::string m[8];
        bool w[4] = {false, false, false, false};
        bool r[3] = {false, false, false};
        const std::string cap = capture(capNb, 0, [&](){
            std::thread t([&](){
                m[0] = writeFrom(src, "lzw", false, 0, user, e[0]);
                w[0] = m[0].empty() && wrote();
                m[1] = writeFrom(src, "none", false, 0, nullptr, e[1]);
                w[1] = m[1].empty() && wrote();
                m[2] = writeFrom(srcF, "zstd", true, 0, user, e[2]);
                w[2] = m[2].empty() && wrote();
                m[3] = writeFrom(src, "zstd", false, 256, user, e[3]);
                w[3] = m[3].empty() && wrote();
                m[4] = readInto(pl, d, user, true, e[4]);
                if(haveCk){
                    m[5] = readInto(pk, d2, user, false, e[5]);
                }
            });
            t.join();
        });
        r[0] = m[4].empty() && holds(d, flipped);
        r[1] = !haveCk || (m[5].empty() && holds(d2, data));
        if(haveCk){
            pattern(d2);
            const std::string cap2 = capture(capNb, 0, [&](){
                std::thread t([&](){ m[6] = readInto(pk, d2, nullptr, false, e[6]); });
                t.join();
            });
            r[2] = cap2.empty() && m[6].empty() && holds(d2, data);
            if(!cap2.empty()) m[6] += " (" + cap2 + ")";
        }
        else r[2] = true;
        const bool ok = cap.empty() && w[0] && w[1] && w[2] && w[3] && r[0] && r[1] && r[2];
        report(ok, std::string("K2 beside a global capture in another thread: an LZW write, an uncompressed write on the legacy default stream, a flipXY zstd write, "
                   "a tiled write and a flipXY LZW read work") + (haveCk ? ", and a file with zstd checksums read on the CPU, on a non-blocking stream and on "
                   "the legacy one" : "") + "; the capture is valid",
               (cap.empty() ? std::string("the capture is valid") : cap) + "; LZW write: " + said(m[0]) + (w[0] ? "" : " (file wrong)") + "; uncompressed: " +
               said(m[1]) + (w[1] ? "" : " (file wrong)") + "; flipXY zstd: " + said(m[2]) + (w[2] ? "" : " (file wrong)") + "; tiled: " + said(m[3]) +
               (w[3] ? "" : " (file wrong)") + "; flipXY LZW read: " + said(m[4]) + (r[0] ? "" : " (data wrong)") + "; checksummed: " + said(m[5]) +
               (r[1] ? "" : " (data wrong)") + ", on the legacy stream: " + said(m[6]) + (r[2] ? "" : " (data wrong)"));
    }
    // (K3) a global capture of a blocking stream here; in another thread, a read and a write given the legacy default
    // stream fail before they queue anything, and a read given a non-blocking stream works
    {
        pattern(d);
        pattern(d2);
        std::string e1, ew, e2, m1, mw, m2;
        const std::string cap = capture(capBl, 0, [&](){
            std::thread t([&](){
                m1 = readInto(pl, d, nullptr, false, e1);
                mw = writeFrom(src, "zstd", false, 0, nullptr, ew);
                m2 = readInto(pl, d2, user, false, e2);
            });
            t.join();
        });
        auto refused = [&](const std::string &e){
            return !e.empty() && isGpu(e) && !mayRun(e) && e.find("was given the legacy default stream") != std::string::npos;
        };
        const bool ok = cap.empty() && refused(m1) && refused(mw) && m2.empty() && untouched(d) && holds(d2, data);
        report(ok, "K3 beside a capture of a blocking stream: a read and a write given the legacy default stream fail before they queue anything (" +
                   m1.substr(0, 70) + "...), a read given a non-blocking stream works; the capture is valid",
               (cap.empty() ? std::string("the capture is valid") : cap) + "; read on the legacy stream: " + (m1.empty() ? "it worked" : m1) +
               "; write on it: " + (mw.empty() ? "it worked" : mw) + "; read on a non-blocking stream: " + said(m2) + (untouched(d) ? "" : "; out was written"));
    }
    // (K4, K5) a capture here, thread-local and then global, and the calls in this thread: a read and a write given the
    // capturing stream fail before they queue anything, a read given another stream works, and after the capture a read
    // on that stream works
    for(const int mode : {1 /* CU_STREAM_CAPTURE_MODE_THREAD_LOCAL */, 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */}){
        const std::string name = mode ? "K4 thread-local" : "K5 global";
        pattern(d);
        pattern(d2);
        std::string e1, ew, e2, e3, m1, mw, m2;
        const std::string cap = capture(capNb, mode, [&](){
            m1 = readInto(pz, d, capNb, false, e1);
            mw = writeFrom(src, "zstd", false, 0, capNb, ew);
            m2 = readInto(pz, d2, user, false, e2);
        });
        auto refused = [&](const std::string &e){
            return !e.empty() && isGpu(e) && !mayRun(e) && e.find("is being captured into a CUDA graph") != std::string::npos;
        };
        const bool keep = untouched(d);
        const std::string m3 = readInto(pz, d, capNb, false, e3);
        const bool ok = cap.empty() && refused(m1) && refused(mw) && m2.empty() && keep && holds(d2, data) && m3.empty() && holds(d, data);
        report(ok, name + " capture in this thread: a read and a write given the capturing stream fail before they queue anything (" + m1.substr(0, 70) +
                   "...), a read given another stream works; the capture is valid; a read on that stream after it works",
               (cap.empty() ? std::string("the capture is valid") : cap) + "; read on the capturing stream: " + (m1.empty() ? "it worked" : m1) +
               "; write on it: " + (mw.empty() ? "it worked" : mw) + "; read on another stream: " + said(m2) + (keep ? "" : "; out was written") +
               "; read on it after the capture: " + said(m3));
    }
    // (K6) gpuTiffRelaxCaptureMode and gpuTiffRestoreCaptureMode, with no capture: relaxed, then the old mode again; -1
    // changes nothing
    {
        auto modeNow = [&](){
            int m = 2;
            if(A->cuThreadExchangeStreamCaptureMode(&m)) return -2;
            int back = m;
            A->cuThreadExchangeStreamCaptureMode(&back);
            return m;
        };
        const int old = gpuTiffRelaxCaptureMode();
        const int inside = modeNow();
        gpuTiffRestoreCaptureMode(old);
        const int after = modeNow();
        gpuTiffRestoreCaptureMode(-1);
        const int still = modeNow();
        report(old == 0 && inside == 2 && after == 0 && still == 0, "K6 gpuTiffRelaxCaptureMode gives 0 and sets relaxed (2); gpuTiffRestoreCaptureMode sets 0 back; -1 changes nothing",
               "old " + std::to_string(old) + ", inside " + std::to_string(inside) + ", after " + std::to_string(after) + ", after -1 " + std::to_string(still));
    }
    for(CUdeviceptr p : {gbuf, src, srcF, d, d2}) A->cuMemFree(p);
    for(const std::string &p : {pz, pl, pk, pw}) std::remove(p.c_str());
}

#ifdef __linux__
// The build id that tells nvCOMP's builds apart (buildIdIn, buildOf): found in made-up program headers, and 0 where the
// object has none, or its notes are not loaded or cut short. Needs no GPU
static void buildIds(){
    // (the segment: a note of another kind, then the build id's)
    alignas(8) unsigned char m[64] = {4,0,0,0, 4,0,0,0, 1,0,0,0, 'G','N','U',0, 9,9,9,9,
                                      4,0,0,0, 20,0,0,0, 3,0,0,0, 'G','N','U',0, 0x36,0x92,0xc9,0x8d,0xef,0xed,0xc0,0x10,0x0f,0x2e,0x8d,0x6f};
    const uint64_t id = 0x3692c98defedc010;
    // (at the end of a page before one that cannot be read, so that a byte read beyond the segment ends the test)
    const size_t page = (size_t)sysconf(_SC_PAGESIZE), n = 56;
    unsigned char* const two = (unsigned char*)mmap(nullptr, 2*page, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if(two == MAP_FAILED || mprotect(two + page, page, PROT_NONE)){ std::printf("FAIL  no memory for the build ids' test\n"); failures++; return; }
    auto look = [&](const char* what, const size_t bytes, const bool loaded, const uint64_t want){
        total++;
        unsigned char* const at = two + page - bytes;
        std::memcpy(at, m, bytes);
        ElfW(Phdr) ph[2] = {};
        ph[0].p_type = loaded ? PT_LOAD : PT_NULL;
        ph[1].p_type = PT_NOTE;
        ph[0].p_vaddr = ph[1].p_vaddr = (uintptr_t)at - 4096;
        ph[0].p_filesz = ph[0].p_memsz = ph[1].p_filesz = ph[1].p_memsz = bytes;
        const uint64_t got = buildIdIn(4096, ph, 2);
        if(got != want){ std::printf("FAIL  build id, %s: %llx, not %llx\n", what, (unsigned long long)got, (unsigned long long)want); failures++; }
    };
    look("whole", n, true, id);
    for(size_t bytes = 0; bytes < n; bytes += 4) look("cut short", bytes, true, 0);
    look("its notes not loaded", n, false, 0);
    m[24] = 4;
    look("an id of 4 bytes", n, true, 0);
    m[24] = 0xff; m[25] = m[26] = m[27] = 0xff;
    look("a length beyond the segment", n, true, 0);
    munmap(two, 2*page);
    total++;
    if(buildIdIn(0, nullptr, 0) || buildOf(nullptr)){ std::printf("FAIL  build id: one found where there is no object\n"); failures++; }
    // (nvCOMP linked into the program: the program's own id, if it has one, which is no nvCOMP's)
    total++;
    const uint64_t own = buildOf(reinterpret_cast<const void*>(&buildIds));
    if(own == id || own != buildOf(reinterpret_cast<const void*>(&compare))){ std::printf("FAIL  build id of this program: %llx\n", (unsigned long long)own); failures++; }
    // (what zstdwork.h makes of it: a version counts as itself only with the id of a build of it that was compared, and any
    // other gets 1.5 times the count)
    using namespace cpptiff_forecast;
    const uint64_t id60 = 0xa1bdce9583047149;
    total++;
    if(versionTried(5300, id) != 5300 || versionTried(6000, id60) != 6000 || versionTried(6000, id) || versionTried(5300, id60) || versionTried(6000, id60 + 1) ||
       versionTried(6000, 0) || versionTried(6200, id60)){ std::printf("FAIL  build id: versionTried takes a build for one that was compared, or one that was for none\n"); failures++; }
    total++;
    Work w;
    w.known = true;
    w.frames = 3; w.blocks = 700; w.sequenceBlocks = 600; w.literalBlocks = 500; w.literals = 40000; w.sequences = 90000;
    const uint64_t count = workBytes(w, 6100, 0), careful = workBytes(w, 0, 0);
    if(count < 90000*12 || careful != count + (count + 1)/2 || workBytes(w, 0, careful + 1) != careful + 1){
        std::printf("FAIL  build id: %llu bytes for a build that was not compared, where %llu are counted\n", (unsigned long long)careful, (unsigned long long)count);
        failures++;
    }
}
#endif

// A frame of zstd's is counted by addFrameAt with a limit of as many blocks as it has, and not with one block less. Needs no GPU
static void blockLimit(){
    using namespace cpptiff_forecast;
    std::vector<uint8_t> v((size_t)1 << 20);
    for(size_t i = 0; i < v.size(); i++) v[i] = (uint8_t)(i % 2 ? i/1400 : i/14 % 251);
    std::vector<uint8_t> f(ZSTD_compressBound(v.size()));
    const size_t n = ZSTD_compress(f.data(), f.size(), v.data(), v.size(), 5);
    const auto at = [&](const uint64_t from, size_t, uint8_t*){ return f.data() + from; };
    Work all, enough, less;
    total++;
    const bool ok = !ZSTD_isError(n) && addFrameAt(all, at, n, v.size()) && all.known && all.blocks > 1;
    if(!ok || !addFrameAt(enough, at, n, v.size(), all.blocks) || !enough.known || enough.blocks != all.blocks || workBytes(enough, 6000, 0) != workBytes(all, 6000, 0) ||
       addFrameAt(less, at, n, v.size(), all.blocks - 1) || less.known || workBytes(less, 6000, 0)){
        std::printf("FAIL  a zstd frame of %llu blocks, counted with a limit of as many and of one less\n", (unsigned long long)all.blocks);
        failures++;
    }
}

// The check of nvCOMP's output (kernels.cu's ct_mark and ct_check), the library's own PTX on this GPU
struct OnGpu {
    CUdeviceptr base = 0;
    CUfunction markFn = nullptr, checkFn = nullptr;
    void drop(){ if(base) A->cuMemFree(base); base = 0; }
    bool room(const uint64_t bytes){ drop(); ck(A->cuMemAlloc(&base, bytes), "cuMemAlloc"); return true; }
    void put(const uint64_t at, const void* from, const size_t n){ if(n) ck(A->cuMemcpyHtoDAsync(base + at, from, n, nullptr), "cuMemcpyHtoDAsync"); ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize"); }
    void get(void* to, const uint64_t at, const size_t n){ ck(A->cuMemcpyDtoHAsync(to, base + at, n, nullptr), "cuMemcpyDtoHAsync"); ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize"); }
    void run(CUfunction f, const uint32_t n, void** args){ ck(A->cuLaunchKernel(f, outputCheckBlocks(n), 1, 1, 256, 1, 1, 0, nullptr, args, nullptr), "cuLaunchKernel"); }
    void mark(OutputCheck c){ void* args[] = {&c.outPtr, &c.outBytes, &c.marked, &c.endMark, &c.keyA, &c.keyB}; run(markFn, c.marked, args); }
    void check(OutputCheck c){ void* args[] = {&c.status, &c.got, &c.outBytes, &c.all, &c.bad, &c.first, &c.outPtr, &c.marked, &c.endMark, &c.keyA, &c.keyB, &c.least}; run(checkFn, c.all, args); }
};
static void outputChecksHere(){
    std::string ptx;
    for(const char* p : cpptiffKernelsPtx) ptx += p;
    CUmodule mod = nullptr;
    OnGpu m;
    ck(A->cuModuleLoadDataEx(&mod, ptx.c_str(), 0, nullptr, nullptr), "cuModuleLoadDataEx (kernels)");
    ck(A->cuModuleGetFunction(&m.markFn, mod, "ct_mark"), "cuModuleGetFunction");
    ck(A->cuModuleGetFunction(&m.checkFn, mod, "ct_check"), "cuModuleGetFunction");
    long tried = 0, wrong = 0;
    for(const uint32_t n : {1u, 2u, 255u, 257u, 3000u, 300000u}) for(const uint32_t lzw : {0u, 5u}) wrong += outputChecks(m, n, lzw, tried);
    m.drop();
    if(A->cuModuleUnload) A->cuModuleUnload(mod);
    total++;
    failures += wrong != 0;
    std::printf("%s the check of nvCOMP's output: %ld of %ld answers wrong\n", wrong ? "FAIL " : "ok   ", wrong, tried);
}

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::string why;
#ifdef __linux__
    buildIds();
#endif
    blockLimit();
    if(!gpuReadTiffAvailable(why)){
        std::printf("GPU tests skipped: %s\n", why.c_str());
        return failures ? 1 : 77;
    }
    A = api(&why);
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    ck(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    const char* const soundOnly = std::getenv("CPPTIFF_TEST_SOUND");
    const std::string mode = argc > 2 ? argv[2] : soundOnly && !std::strcmp(soundOnly, "1") ? "sound" : "";
    if(!mode.empty() && mode != "damaged" && mode != "sound" && mode != "big" && mode != "capture"){
        std::printf("FAIL  no such mode: %s (damaged, sound, big or capture)\n", mode.c_str());
        return 1;
    }
    // (gpuTest <dir> capture: the capture checks only, in a process of their own, before the library's first GPU call)
    if(mode == "capture"){
        captureChecks(dir);
        std::printf("\n%d/%d GPU capture checks passed\n", total - failures, total);
        return failures ? 1 : 0;
    }
    const bool onlyDamaged = mode == "damaged", sound = mode == "sound";
    if(sound) std::printf("sound: the damaged and crafted files are left out (their checks: gpuTest <folder> damaged)\n");
    if(!onlyDamaged) outputChecksHere();
    std::string nvWhy;
    const bool haveNv = nvcomp(A, &nvWhy) && nvcompRunsHere(A);
    std::printf("GPU reads with %s%s\n", haveNv ? (A->nvcompPath+" (nvCOMP "+A->nvcompVersion+")").c_str() : ("no nvCOMP ("+nvWhy+")").c_str(),
                !std::getenv("CPPTIFF_GPU_LZW") ? "" : std::atoi(std::getenv("CPPTIFF_GPU_LZW")) == 0 ? ", LZW decoded on the host" : ", LZW decoded on the GPU");
    // (every read here must be read on the GPU: none passes by being read on the CPU, as a file the GPU path does
    // not take would be; without nvCOMP, where zstd and deflate strips are decoded on the host, which strict mode
    // refuses, not strict)
    // (CPPTIFF_GPU_TEST_NO_CPU=1, a setting for the tests only: a read that would be read on the CPU fails instead;
    // CPPTIFF_GPU_STRICT=1: a read whose zstd or deflate strips would be decoded on the host for want of nvCOMP fails)
    auto strict = [&](bool on){
        setEnv("CPPTIFF_GPU_STRICT", on && haveNv ? "1" : nullptr);
        setEnv("CPPTIFF_GPU_TEST_NO_CPU", on && haveNv ? "1" : nullptr);
    };
    strict(true);
    // A damaged or unusual file read with CPPTIFF_GPU_STRICT=1 alone (nvCOMP there): read as the CPU reads it, failing
    // where the CPU read fails and only there, since strict mode refuses only what nvCOMP's absence sends to the host
    auto strictAlone = [&](const std::string &path, bool cpuFails, const std::string &label){
        if(!haveNv) return;
        setEnv("CPPTIFF_GPU_TEST_NO_CPU", nullptr);
        setEnv("CPPTIFF_GPU_STRICT", "1");
        compare({path}, {{}}, false, label + " (CPPTIFF_GPU_STRICT=1 alone)", cpuFails);
        strict(true);
    };
    // The library's answer to which nvCOMP it uses (gpuTiffNvcompVersion): this test's own load's
    {
        total++;
        std::string version, why;
        const bool ok = gpuTiffNvcompVersion(version, why);
        if(ok != haveNv || (ok && version != A->nvcompVersion) || (!ok && why.empty()) || (ok && !why.empty())){
            std::printf("FAIL  gpuTiffNvcompVersion: %s \"%s\" (\"%s\"), where this test loaded %s\n", ok ? "true" : "false", version.c_str(),
                        why.c_str(), haveNv ? A->nvcompVersion.c_str() : "none");
            failures++;
        }
        else std::printf("ok    gpuTiffNvcompVersion: %s\n", ok ? version.c_str() : ("none: "+why).c_str());
    }
    std::mt19937 rng(91);
    // (smooth data, so that the predictor and the codecs have something to do, with noise in the low bits)
    auto make = [&](const Spec &s){
        const uint64_t es = s.bits/8, n = s.x*s.y*s.z*s.spp;
        std::vector<uint8_t> v(n*es);
        for(uint64_t i = 0; i < n; i++){
            const uint64_t val = (i/s.spp % s.x)*3 + (i/(s.spp*s.x) % s.y)*5 + (rng() & 7);
            for(uint64_t b = 0; b < es; b++) v[i*es + b] = (uint8_t)(val >> (8*b));
        }
        return v;
    };
    int fileNo = 0;
    auto fileFor = [&](const Spec &s){
        const std::string path = dir + "/gpu_" + std::to_string(fileNo++) + ".tif";
        if(!writeStack(path, s, make(s))){ std::printf("FAIL  could not write %s\n", path.c_str()); failures++; return std::string(); }
        return path;
    };

    if(!onlyDamaged){
    // Codecs, predictors, sample sizes, byte orders, strips and tiles, color, both layouts, slice ranges
    const uint16_t codecs[] = {COMPRESSION_NONE, COMPRESSION_LZW, COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE};
    const char* codecNames[] = {"none", "lzw", "zstd", "deflate"};
    struct Layout { const char* name; uint64_t x, y, z, spp; uint32_t rps, tile; bool planar; };
    const Layout layouts[] = {
        {"strips7", 50, 37, 5, 1, 7, 0, false},
        {"strip1", 33, 20, 3, 1, 1, 0, false},
        {"whole", 64, 48, 4, 1, 48, 0, false},
        {"tiles", 70, 45, 3, 1, 0, 32, false},
        {"rgb", 40, 30, 3, 3, 8, 0, false},
        {"rgba-tiles", 40, 30, 2, 4, 0, 16, false},
        {"planar", 40, 30, 3, 3, 10, 0, true},
    };
    for(int ci = 0; ci < 4; ci++)
        for(const Layout &l : layouts)
            for(uint64_t bits : {8, 16, 32, 64})
                for(bool be : {false, true})
                    for(uint16_t pred : {(uint16_t)PREDICTOR_NONE, (uint16_t)PREDICTOR_HORIZONTAL}){
                        if(codecs[ci] == COMPRESSION_NONE && pred != PREDICTOR_NONE) continue;
                        if(bits == 8 && be) continue;
                        const Spec s{l.x, l.y, l.z, l.spp, bits, (uint16_t)(bits >= 32 ? SAMPLEFORMAT_IEEEFP : SAMPLEFORMAT_UINT),
                                     codecs[ci], pred, l.rps, l.tile, l.planar, be};
                        const std::string path = fileFor(s);
                        if(path.empty()) continue;
                        const std::string label = std::string(codecNames[ci]) + " " + l.name + " " + std::to_string(bits) + "-bit" +
                                                  (be ? " BE" : "") + (pred == PREDICTOR_HORIZONTAL ? " predictor" : "");
                        for(bool flip : {false, true}){
                            compare({path}, {{}}, flip, label + (flip ? " flip" : ""));
                            compare({path}, {{1, l.z}}, flip, label + " [1,z)" + (flip ? " flip" : ""));
                            compare({path}, {{l.z - 1}}, flip, label + " last" + (flip ? " flip" : ""));
                        }
                        std::remove(path.c_str());
                    }

    // ImageJ stacks, both byte orders, gray and RGB, a slice range
    for(bool be : {false, true})
        for(uint64_t spp : {1, 3})
            for(uint64_t bits : {8, 16, 32}){
                const Spec s{48, 32, 6, spp, bits, 1, COMPRESSION_NONE, PREDICTOR_NONE, 32, 0, false, be};
                const std::string path = dir + "/gpu_ij_" + std::to_string(fileNo++) + ".tif";
                if(!writeImageJ(path, make(s), s.x, s.y, s.z, spp, bits, be)){ failures++; continue; }
                const std::string label = std::string("imagej ") + std::to_string(bits) + "-bit spp " + std::to_string(spp) + (be ? " BE" : "");
                for(bool flip : {false, true}){
                    compare({path}, {{}}, flip, label + (flip ? " flip" : ""));
                    compare({path}, {{2, 5}}, flip, label + " [2,5)" + (flip ? " flip" : ""));
                }
                std::remove(path.c_str());
            }

    // A batch: files of different codecs and types read in one call, with ranges
    {
        const Spec a{60, 40, 7, 1, 16, 1, COMPRESSION_ZSTD, PREDICTOR_HORIZONTAL, 9, 0, false, false};
        const Spec b{30, 50, 4, 3, 8, 1, COMPRESSION_LZW, PREDICTOR_NONE, 5, 0, false, false};
        const Spec c{45, 45, 5, 1, 32, 3, COMPRESSION_ADOBE_DEFLATE, PREDICTOR_NONE, 0, 16, false, true};
        const std::string pa = fileFor(a), pb = fileFor(b), pc = fileFor(c);
        for(bool flip : {false, true})
            compare({pa, pb, pc, pa}, {{}, {1, 3}, {}, {6}}, flip, std::string("batch") + (flip ? " flip" : ""));
        std::remove(pa.c_str()); std::remove(pb.c_str()); std::remove(pc.c_str());
    }

    // A big stack in several parts (CPPTIFF_GPU_PART_MAX_MB=1 below makes each part 1 MB)
    {
        const Spec s{512, 512, 12, 1, 16, 1, COMPRESSION_ZSTD, PREDICTOR_NONE, 64, 0, false, false};
        const std::string path = fileFor(s);
        setEnv("CPPTIFF_GPU_PART_MAX_MB", "1");
        for(bool flip : {false, true}) compare({path}, {{}}, flip, std::string("parts") + (flip ? " flip" : ""));
        setEnv("CPPTIFF_GPU_PART_MAX_MB", nullptr);
        std::remove(path.c_str());
    }

    // Stacks whose directories differ from the first in rows per strip (more and fewer), codec and predictor, strips
    // and tiles and tile size, chunky and planar color: the GPU reads each directory by its own layout, as the CPU
    // reader does; a directory of another size, sample size or number of samples, which the CPU reader refuses, the
    // GPU read must refuse too
    {
        const uint16_t Z = COMPRESSION_ZSTD, L = COMPRESSION_LZW, N = COMPRESSION_NONE, Dfl = COMPRESSION_ADOBE_DEFLATE;
        const uint16_t P0 = PREDICTOR_NONE, P2 = PREDICTOR_HORIZONTAL, U = SAMPLEFORMAT_UINT;
        struct M { const char* name; std::vector<Spec> specs; bool fails; };
        const std::vector<M> mixes = {
            {"rows per strip 24 then 8", {{40, 24, 1, 1, 16, U, Z, P0, 24, 0, false, false}, {40, 24, 1, 1, 16, U, Z, P0, 8, 0, false, false},
                                          {40, 24, 1, 1, 16, U, Z, P0, 8, 0, false, false}}, false},
            {"rows per strip 5 then 24", {{40, 24, 1, 1, 16, U, L, P0, 5, 0, false, false}, {40, 24, 1, 1, 16, U, L, P0, 24, 0, false, false},
                                          {40, 24, 1, 1, 16, U, L, P0, 7, 0, false, false}}, false},
            {"codecs", {{50, 30, 1, 1, 16, U, Z, P2, 7, 0, false, false}, {50, 30, 1, 1, 16, U, L, P0, 9, 0, false, false},
                        {50, 30, 1, 1, 16, U, Dfl, P2, 30, 0, false, false}, {50, 30, 1, 1, 16, U, N, P0, 4, 0, false, false}}, false},
            {"strips then tiles", {{70, 45, 1, 1, 16, U, Z, P0, 8, 0, false, false}, {70, 45, 1, 1, 16, U, Z, P0, 0, 32, false, false},
                                   {70, 45, 1, 1, 16, U, L, P0, 0, 16, false, false}}, false},
            {"tiles then strips", {{70, 45, 1, 1, 8, U, Dfl, P0, 0, 16, false, false}, {70, 45, 1, 1, 8, U, Dfl, P0, 11, 0, false, false}}, false},
            {"chunky then planar", {{40, 30, 1, 3, 16, U, Z, P0, 10, 0, false, false}, {40, 30, 1, 3, 16, U, Z, P0, 7, 0, true, false},
                                    {40, 30, 1, 3, 16, U, N, P0, 30, 0, false, false}}, false},
            {"planar then chunky", {{40, 30, 1, 3, 8, U, L, P0, 6, 0, true, false}, {40, 30, 1, 3, 8, U, L, P0, 6, 0, false, false}}, false},
            {"another size", {{40, 24, 1, 1, 16, U, Z, P0, 8, 0, false, false}, {80, 48, 1, 1, 16, U, Z, P0, 8, 0, false, false}}, true},
            {"another sample size", {{40, 24, 1, 1, 16, U, Z, P0, 8, 0, false, false}, {40, 24, 1, 1, 8, U, Z, P0, 8, 0, false, false}}, true},
            {"another number of samples", {{40, 24, 1, 3, 8, U, N, P0, 8, 0, false, false}, {40, 24, 1, 1, 8, U, N, P0, 8, 0, false, false}}, true},
        };
        for(const M &m : mixes){
            const std::string path = dir + "/gpu_mixed_" + std::to_string(fileNo++) + ".tif";
            if(!writeMixed(path, m.specs, make)){ std::printf("FAIL  could not write %s\n", path.c_str()); failures++; continue; }
            const uint64_t z = m.specs.size();
            for(bool flip : {false, true}){
                const std::string label = std::string("mixed directories: ") + m.name + (flip ? " flip" : "");
                compare({path}, {{}}, flip, label, m.fails);
                if(!m.fails){
                    compare({path}, {{1, z}}, flip, label + " [1,z)");
                    compare({path}, {{z - 1}}, flip, label + " last");
                }
            }
            std::remove(path.c_str());
        }
    }

    // The buffers kept between reads freed (gpuReleaseTiffBuffers), and the context reset (as MATLAB's reset(gpuDevice) resets
    // it): the reads after make new buffers, and write nothing into memory that is no longer theirs
    {
        const Spec s{512, 512, 8, 1, 16, 1, COMPRESSION_ZSTD, PREDICTOR_HORIZONTAL, 32, 0, false, false};
        const Spec l{300, 200, 4, 1, 16, 1, COMPRESSION_LZW, PREDICTOR_NONE, 16, 0, false, false};
        const std::string ps = fileFor(s), pl = fileFor(l);
        for(bool flip : {false, true}) compare({ps, pl}, {{}, {}}, flip, std::string("before freeing the buffers") + (flip ? " flip" : ""));
        gpuReleaseTiffBuffers();
        gpuReleaseTiffBuffers();
        for(bool flip : {false, true}) compare({ps, pl}, {{}, {}}, flip, std::string("after freeing the buffers") + (flip ? " flip" : ""));
        if(A->cuDevicePrimaryCtxReset){
            const uint64_t each = (uint64_t)64 << 20;
            std::vector<CUdeviceptr> fill = resetAndFill(dev, ctx, each, 16);
            for(bool flip : {false, true}) compare({ps, pl}, {{}, {}}, flip, std::string("after a reset") + (flip ? " flip" : ""));
            total++;
            if(!unchanged(fill, each)){ std::printf("FAIL  after a reset: a read wrote into memory allocated after it\n"); failures++; }
            gpuReleaseTiffBuffers();
            compare({ps}, {{}}, false, "after a reset and freeing the buffers");
        }
        else std::printf("(no cuDevicePrimaryCtxReset: the reset case is left out)\n");
        std::remove(ps.c_str());
        std::remove(pl.c_str());
    }

    }  // (!onlyDamaged)

    if(!sound){
    // A stack whose list of directories breaks off after its second slice: a GPU read of all of it fails, saying so, and
    // one of those slices works
    {
        const Spec s{64, 64, 4, 1, 16, 1, COMPRESSION_LZW, PREDICTOR_NONE, 16, 0, false, false};
        const std::string path = fileFor(s);
        TiffInfo info;
        FILE* fp = getTiffInfo(path.c_str(), info) || info.offsets.size() != 4 ? nullptr : std::fopen(path.c_str(), "r+b");
        const uint8_t none[2] = {0, 0};   // (its number of entries)
        const bool made = fp && std::fseek(fp, (long)info.offsets[2], SEEK_SET) == 0 && std::fwrite(none, 1, 2, fp) == 2;
        if(fp) std::fclose(fp);
        if(made){
            mustFail(path, {}, s.x*s.y*s.z*2, "only its first 2 slices can be read", "directories that break off");
            compare({path}, {{0, 2}}, false, "the slices before directories break off");
        }
        else { std::printf("FAIL  could not damage a directory\n"); failures++; }
        std::remove(path.c_str());
    }

    // A damaged deflate strip (its zlib header intact): the CPU read fails, and so must the GPU read
    {
        const Spec s{64, 64, 3, 1, 16, 1, COMPRESSION_ADOBE_DEFLATE, PREDICTOR_NONE, 16, 0, false, false};
        const std::string path = fileFor(s);
        TIFF* tif = TIFFOpen(path.c_str(), "r");
        bool made = false;
        if(tif){
            TIFFSetDirectory(tif, 1);
            const uint64_t at = TIFFGetStrileOffset(tif, 2), n = TIFFGetStrileByteCount(tif, 2);
            TIFFClose(tif);
            FILE* fp = std::fopen(path.c_str(), "r+b");
            if(fp && n > 12){
                std::vector<uint8_t> junk(n - 8, 0x5a);
                made = std::fseek(fp, (long)(at + 4), SEEK_SET) == 0 && std::fwrite(junk.data(), 1, junk.size(), fp) == junk.size();
            }
            if(fp) std::fclose(fp);
        }
        if(made) compare({path}, {{}}, false, "damaged deflate strip", true);
        else { std::printf("FAIL  could not damage the deflate file\n"); failures++; }
        std::remove(path.c_str());
    }

    // Damaged deflate strips that inflate to the strip's size: a byte of stored (incompressible) data changed, and the
    // Adler-32 changed. zlib, and so the CPU reader, fails on their checksums, and so must the GPU read: nvCOMP checks
    // none, so the GPU checks it (kernels.cu's ct_adler)
    for(int k = 0; k < 2; k++){
        const Spec s{256, 64, 3, 1, 8, 1, COMPRESSION_ADOBE_DEFLATE, PREDICTOR_NONE, 64, 0, false, false};
        const std::string path = dir + "/gpu_adler_" + std::to_string(fileNo++) + ".tif";
        std::vector<uint8_t> noise(s.x*s.y*s.z);
        for(auto &b : noise) b = (uint8_t)rng();
        bool made = writeStack(path, s, noise);
        TIFF* tif = made ? TIFFOpen(path.c_str(), "r") : nullptr;
        made = false;
        if(tif){
            TIFFSetDirectory(tif, 1);
            const uint64_t at = TIFFGetStrileOffset(tif, 0), n = TIFFGetStrileByteCount(tif, 0);
            TIFFClose(tif);
            std::vector<uint8_t> f = readFile(path);
            if(n > 100 && at + n <= f.size()){
                if(k == 0) f[at + n/2] ^= 0x10;                  // (a byte of the data)
                else f[at + n - 1] ^= 0x01;                      // (the checksum's last byte)
                made = writeFile(path, f);
            }
        }
        const std::string label = k == 0 ? "deflate strip with a data byte changed" : "deflate strip with its Adler-32 changed";
        if(!made){ std::printf("FAIL  could not make the %s\n", label.c_str()); failures++; continue; }
        compare({path}, {{}}, false, label + " (strict)", true);
        strict(false);
        compare({path}, {{}}, false, label, true);
        mustFail(path, {}, s.x*s.y*s.z, "could not be read", label);
        strict(true);
        strictAlone(path, true, label);
        std::remove(path.c_str());
    }

    }  // (!sound)

    // A slice's short last strip, stored with its rows and (not in the sound mode, being made by hand) with all the rows of the others (some writers do), decoded on the GPU
    for(const uint16_t comp : {(uint16_t)COMPRESSION_ZSTD, (uint16_t)COMPRESSION_ADOBE_DEFLATE, (uint16_t)COMPRESSION_LZW})
        for(const uint16_t pred : {(uint16_t)PREDICTOR_NONE, (uint16_t)PREDICTOR_HORIZONTAL})
            for(const uint64_t rps : {(uint64_t)37, (uint64_t)256, (uint64_t)1024})
                for(const uint64_t spp : {(uint64_t)1, (uint64_t)3})
                    for(const uint64_t rows : {(uint64_t)1, rps/3, rps - 1}){
                        if(rps == 1024 && spp == 3) continue;
                        const uint64_t y = (rps == 37 ? 4 : 1)*rps + rows;
                        Spec s{211, y, 4, spp, 16, SAMPLEFORMAT_UINT, comp, pred, (uint32_t)rps, 0, spp == 3 && rps == 37, false};
                        const std::string label = std::string(comp == COMPRESSION_ZSTD ? "zstd" : comp == COMPRESSION_LZW ? "LZW" : "deflate")+(pred == PREDICTOR_HORIZONTAL ? " predictor" : "")+
                                                  ", "+std::to_string(spp)+" samples, "+std::to_string(rps)+" rows a strip, a last strip of "+std::to_string(rows)+" rows";
                        for(const bool whole : {false, true}){
                            if(whole && sound) continue;
                            const std::string path = dir + "/gpu_last_" + std::to_string(fileNo++) + ".tif";
                            if(whole) s.y = (y + rps - 1)/rps*rps;
                            if(!(whole ? writeStoredWhole(path, s, make(s), y) : writeStack(path, s, make(s)))){ std::printf("FAIL  could not write %s\n", path.c_str()); failures++; continue; }
                            for(const bool flip : {false, true}) compare({path}, {{}}, flip, label+(whole ? " stored with all its rows" : "")+(flip ? " flip" : ""));
                            std::remove(path.c_str());
                        }
                    }

    if(!sound){
    // zstd strips: a frame whose first block claims more bytes than a block holds (the CPU read fails, and the GPU read
    // goes to it: frames are checked before nvCOMP is given them); a frame followed by 4 bytes more (the CPU reader reads it, and the GPU read reads it on the CPU)
    {
        const Spec s{200, 120, 3, 1, 16, 1, COMPRESSION_ZSTD, PREDICTOR_NONE, 40, 0, false, false};
        const std::vector<uint8_t> data = make(s);
        const std::string path = dir + "/gpu_zstd_bad_" + std::to_string(fileNo++) + ".tif";
        bool made = writeStack(path, s, data);
        TIFF* tif = made ? TIFFOpen(path.c_str(), "r") : nullptr;
        made = false;
        if(tif){
            TIFFSetDirectory(tif, 1);
            const uint64_t at = TIFFGetStrileOffset(tif, 1), n = TIFFGetStrileByteCount(tif, 1);
            TIFFClose(tif);
            std::vector<uint8_t> f = readFile(path);
            const uint64_t b = at + n <= f.size() ? zstdFirstBlock(f, at, n) : 0;
            if(b){
                // (a compressed block, the last one, of 2^21 - 1 bytes: more than a block holds and than the strip has)
                putLE(f, b, (uint64_t)0x1FFFFF << 3 | 2u << 1 | 1u, 3);
                made = writeFile(path, f);
            }
        }
        if(!made){ std::printf("FAIL  could not damage the zstd file\n"); failures++; }
        else{
            compare({path}, {{}}, false, "zstd block bigger than a block (strict)", true);
            strict(false);
            compare({path}, {{}}, false, "zstd block bigger than a block", true);
            mustFail(path, {}, s.x*s.y*s.z*2, "could not be read", "zstd block bigger than a block");
            strict(true);
        }
        std::remove(path.c_str());
        // the same strips, each with 4 bytes after its frame
        const std::string good = dir + "/gpu_zstd_good_" + std::to_string(fileNo++) + ".tif", padded = dir + "/gpu_zstd_pad_" + std::to_string(fileNo++) + ".tif";
        made = writeStack(good, s, data);
        TIFF* in = made ? TIFFOpen(good.c_str(), "r") : nullptr;
        TIFF* out = in ? TIFFOpen(padded.c_str(), "w8l") : nullptr;
        made = in && out;
        for(uint64_t k = 0; made && k < s.z; k++){
            TIFFSetDirectory(in, (tdir_t)k);
            TIFFSetField(out, TIFFTAG_IMAGEWIDTH, (uint32_t)s.x);
            TIFFSetField(out, TIFFTAG_IMAGELENGTH, (uint32_t)s.y);
            TIFFSetField(out, TIFFTAG_BITSPERSAMPLE, (uint16_t)16);
            TIFFSetField(out, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1);
            TIFFSetField(out, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD);
            TIFFSetField(out, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            TIFFSetField(out, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
            TIFFSetField(out, TIFFTAG_ROWSPERSTRIP, s.rps);
            for(uint32_t i = 0; made && i < TIFFNumberOfStrips(in); i++){
                std::vector<uint8_t> raw((size_t)TIFFGetStrileByteCount(in, i) + 4, 0x5a);
                made = TIFFReadRawStrip(in, i, raw.data(), (tmsize_t)raw.size() - 4) == (tmsize_t)raw.size() - 4 &&
                       TIFFWriteRawStrip(out, i, raw.data(), (tmsize_t)raw.size()) == (tmsize_t)raw.size();
            }
            made = made && TIFFWriteDirectory(out);
        }
        if(in) TIFFClose(in);
        if(out) TIFFClose(out);
        if(!made){ std::printf("FAIL  could not write the padded zstd file\n"); failures++; }
        else{
            // (in strict mode the read fails, as it goes to the CPU reader; without nvCOMP the host decodes it)
            if(haveNv) mustFail(padded, {}, s.x*s.y*s.z*2, "would have been read on the CPU (CPPTIFF_GPU_TEST_NO_CPU)", "zstd frames with bytes after them (strict)");
            strict(false);
            compare({padded}, {{}}, false, "zstd frames with bytes after them (read on the CPU)");
            strict(true);
            strictAlone(padded, false, "zstd frames with bytes after them");
        }
        std::remove(good.c_str());
        std::remove(padded.c_str());
    }

    // Byte counts and offsets past the end of the file, as damaged or crafted files have them: a BigTIFF's zstd strip
    // of 2^64 - 64 bytes (its staging, sized for it, wrapped to 1 MB, and the host read passed libtiff -64 bytes, which
    // read to the end of the file into it), an uncompressed strip at 2^64 - 4096, LZW and zstd strips of a classic TIFF
    // claiming 4 GB; the GPU read goes to the CPU reader, which fails, before it sizes or writes any staging
    {
        struct C { const char* label; bool big; uint16_t comp; uint16_t tag; uint64_t value; };
        const C cs[] = {
            {"BigTIFF zstd strip of 2^64 - 64 bytes", true, COMPRESSION_ZSTD, TIFFTAG_STRIPBYTECOUNTS, 0xFFFFFFFFFFFFFFC0ull},
            {"BigTIFF deflate strip of 2^64 - 64 bytes", true, COMPRESSION_ADOBE_DEFLATE, TIFFTAG_STRIPBYTECOUNTS, 0xFFFFFFFFFFFFFFC0ull},
            {"BigTIFF LZW strip of 2^63 bytes", true, COMPRESSION_LZW, TIFFTAG_STRIPBYTECOUNTS, 0x8000000000000000ull},
            {"BigTIFF uncompressed strip at 2^64 - 4096", true, COMPRESSION_NONE, TIFFTAG_STRIPOFFSETS, 0xFFFFFFFFFFFFF000ull},
            {"classic TIFF zstd strip of 4 GB", false, COMPRESSION_ZSTD, TIFFTAG_STRIPBYTECOUNTS, 0xFFFFFF00ull},
            {"classic TIFF LZW strip of 4 GB", false, COMPRESSION_LZW, TIFFTAG_STRIPBYTECOUNTS, 0xFFFFFF00ull},
            {"classic TIFF uncompressed strip at 4 GB", false, COMPRESSION_NONE, TIFFTAG_STRIPOFFSETS, 0xFFFFF000ull},
        };
        for(const C &c : cs){
            const Spec s{96, 64, 3, 1, 16, 1, c.comp, PREDICTOR_NONE, 16, 0, false, false};
            const std::string path = dir + "/gpu_crafted_" + std::to_string(fileNo++) + ".tif";
            TIFF* tif = TIFFOpen(path.c_str(), c.big ? "w8l" : "wl");
            bool made = tif != nullptr;
            const std::vector<uint8_t> data = make(s);
            for(uint64_t k = 0; made && k < s.z; k++) made = writeDir(tif, s, data.data() + k*s.x*s.y*2);
            if(tif) TIFFClose(tif);
            made = made && patchTag(path, 1, c.tag, 2, c.value);
            if(!made){ std::printf("FAIL  could not make the %s\n", c.label); failures++; continue; }
            compare({path}, {{}}, false, std::string(c.label) + " (strict)", true);
            strict(false);
            compare({path}, {{}}, false, c.label, true);
            mustFail(path, {}, s.x*s.y*s.z*2, "could not be read", c.label);
            strict(true);
            strictAlone(path, true, c.label);
            std::remove(path.c_str());
        }
    }

    // ImageJ stacks whose data offset is past the end: classic (an offset of 4 GB), and a BigTIFF one near 2^64, where
    // offset + 2 slices wrapped to the start of the file and the GPU read read the header's bytes as slice 2 (the
    // check, as the CPU reader's, made without overflowing)
    {
        const uint64_t x = 48, y = 32, z = 6;
        const Spec s{x, y, z, 1, 16, 1, COMPRESSION_NONE, PREDICTOR_NONE, (uint32_t)y, 0, false, false};
        const std::string classic = dir + "/gpu_ij_far_" + std::to_string(fileNo++) + ".tif";
        if(!writeImageJ(classic, make(s), x, y, z, 1, 16, false) || !patchTag(classic, 0, TIFFTAG_STRIPOFFSETS, 0, 0xFFFFF000ull)){
            std::printf("FAIL  could not make the ImageJ file\n"); failures++;
        }
        else{
            strict(false);
            mustFail(classic, {2, 3}, x*y*2, "ends before its image data does", "ImageJ stack with its data at 4 GB");
            strict(true);
        }
        std::remove(classic.c_str());
        const std::string big = dir + "/gpu_ij_big_" + std::to_string(fileNo++) + ".tif";
        TIFF* tif = TIFFOpen(big.c_str(), "w8l");
        bool made = tif != nullptr;
        if(made){
            const std::string desc = "ImageJ=1.11a\nimages=" + std::to_string(z) + "\nslices=" + std::to_string(z) + "\n";
            Spec one = s;
            one.z = 1;
            TIFFSetField(tif, TIFFTAG_IMAGEDESCRIPTION, desc.c_str());
            made = writeDir(tif, one, make(one).data());
            TIFFClose(tif);
        }
        // (2 slices before the end of the 64-bit offsets: slice 2 at offset 16)
        const uint64_t slice = x*y*2;
        made = made && patchTag(big, 0, TIFFTAG_STRIPOFFSETS, 0, 0ull - 2*slice + 16);
        TiffInfo info;
        if(!made || getTiffInfo(big.c_str(), info) || !info.imageJ){ std::printf("FAIL  could not make the BigTIFF ImageJ file\n"); failures++; }
        else{
            strict(false);
            mustFail(big, {2, 3}, slice, "ends before its image data does", "BigTIFF ImageJ stack with its data at 2^64 - 2 slices");
            strict(true);
            // (the CPU reader must refuse it too, writing nothing)
            std::vector<uint8_t> cpuOut(slice, 0xab);
            const bool cpuRead = readTiffParallelInfo(big.c_str(), info, cpuOut.data(), 0, {2, 3}) != nullptr;
            bool untouched = true;
            for(uint8_t v : cpuOut) untouched = untouched && v == 0xab;
            total++;
            if(cpuRead || !untouched){
                std::printf("FAIL  BigTIFF ImageJ stack with its data at 2^64 - 2 slices: the CPU read %s\n",
                            cpuRead ? "read it" : "failed but wrote into its output");
                failures++;
            }
            else std::printf("ok    BigTIFF ImageJ stack with its data at 2^64 - 2 slices: the CPU read refuses it too, writing nothing\n");
        }
        std::remove(big.c_str());
    }

    // Sizes that do not fit in 64 bits, with the CPU reader's messages: an ImageJ stack claiming 2^60 slices (its data
    // cannot fit in the file), and a file of 4294967295 x 4294967295 16-bit pixels
    {
        const uint64_t x = 48, y = 32;
        const Spec s{x, y, 1, 1, 16, 1, COMPRESSION_NONE, PREDICTOR_NONE, (uint32_t)y, 0, false, false};
        const std::string ij = dir + "/gpu_ij_many_" + std::to_string(fileNo++) + ".tif";
        TIFF* tif = TIFFOpen(ij.c_str(), "w8l");
        bool made = tif != nullptr;
        if(made){
            const std::string desc = "ImageJ=1.11a\nimages=1152921504606846976\nslices=1152921504606846976\n";
            TIFFSetField(tif, TIFFTAG_IMAGEDESCRIPTION, desc.c_str());
            made = writeDir(tif, s, make(s).data());
            TIFFClose(tif);
        }
        TiffInfo info;
        if(!made || getTiffInfo(ij.c_str(), info) || !info.imageJ){ std::printf("FAIL  could not make the ImageJ stack of 2^60 slices\n"); failures++; }
        else{
            strict(false);
            mustFail(ij, {}, 64, "File \"" + ij + "\" ends before its image data does", "ImageJ stack of 2^60 slices");
            strict(true);
        }
        std::remove(ij.c_str());
        const std::string wide = fileFor(s);
        TiffInfo wi;
        if(wide.empty() || !patchTag(wide, 0, TIFFTAG_IMAGEWIDTH, 0, 0xFFFFFFFFull) || !patchTag(wide, 0, TIFFTAG_IMAGELENGTH, 0, 0xFFFFFFFFull) ||
           !patchTag(wide, 0, TIFFTAG_ROWSPERSTRIP, 0, 0xFFFFFFFFull)){
            std::printf("FAIL  could not make the file of 4294967295 x 4294967295 pixels\n"); failures++;
        }
        else if(getTiffInfo(wide.c_str(), wi)) std::printf("note  the file of 4294967295 x 4294967295 pixels does not open (getTiffInfo refuses it): its message is not reached\n");
        else{
            strict(false);
            mustFail(wide, {}, 64, "File \"" + wide + "\" is 4294967295 x 4294967295 x 1 pixels, more bytes than memory can hold",
                     "a file of 4294967295 x 4294967295 16-bit pixels");
            strict(true);
        }
        std::remove(wide.c_str());
    }

    }  // (!sound)

    // A failure after part n's GPU work was queued (CPPTIFF_GPU_TEST_FAIL=part:n; parts of 1 MB): the read returns once
    // the work queued on both slots has finished, and writes nothing into its output after (that work, still running
    // when the call returned, wrote there), and the slots are used again by the reads after
    {
        const Spec s{512, 512, 16, 1, 16, 1, COMPRESSION_LZW, PREDICTOR_HORIZONTAL, 16, 0, false, false};
        const std::string path = fileFor(s);
        setEnv("CPPTIFF_GPU_PART_MAX_MB", "1");
        for(const char* f : {"part:1", "part:2", "part:5"}){
            setEnv("CPPTIFF_GPU_TEST_FAIL", f);
            mustFail(path, {}, s.x*s.y*s.z*2, "CPPTIFF_GPU_TEST_FAIL", std::string("a failure at ") + f);
            setEnv("CPPTIFF_GPU_TEST_FAIL", nullptr);
            compare({path}, {{}}, false, std::string("the read after a failure at ") + f);
        }
        // (and zstd and deflate strips in parts of 1 MB. Where in a part's work the copy of what its check found is queued shows
        // in no read, only in how fast other GPU work runs beside reads: see the copy of checkAt in src/gpureadtiff.cpp)
        for(const uint16_t cc : {(uint16_t)COMPRESSION_ZSTD, (uint16_t)COMPRESSION_ADOBE_DEFLATE}){
            Spec q = s;
            q.comp = cc;
            const std::string pq = fileFor(q);
            compare({pq}, {{}}, false, std::string(cc == COMPRESSION_ZSTD ? "zstd" : "deflate") + " strips in parts of 1 MB");
            std::remove(pq.c_str());
        }
        setEnv("CPPTIFF_GPU_PART_MAX_MB", nullptr);
        std::remove(path.c_str());
    }

    if(!sound){
    // zstd frames with a content checksum (XXH64, which nvCOMP does not check and libtiff's zstd does): read on the CPU,
    // which checks it, so that a frame damaged inside its entropy-coded data, which still decodes to the strip's size,
    // fails as the CPU read fails (on the GPU it read as data), and an undamaged one reads as on the CPU
    {
        const Spec s{200, 120, 3, 1, 16, 1, COMPRESSION_ZSTD, PREDICTOR_NONE, 40, 0, false, false};
        const std::vector<uint8_t> data = make(s);
        const std::string good = dir + "/gpu_zsum_" + std::to_string(fileNo++) + ".tif", bad = dir + "/gpu_zsum_bad_" + std::to_string(fileNo++) + ".tif";
        // (the damage: a byte of a compressed block changed where the frame still decodes, checksum aside, to the strip's
        // size with other values)
        bool damaged = false;
        auto damage = [&](uint64_t k, uint32_t i, std::vector<uint8_t> &f){
            if(k != 1 || i != 1) return;
            const uint64_t want = s.rps*s.x*2;
            ZSTD_DCtx* dc = ZSTD_createDCtx();
            ZSTD_DCtx_setParameter(dc, ZSTD_d_forceIgnoreChecksum, ZSTD_d_ignoreChecksum);
            std::vector<uint8_t> out(want + 16), ref(want + 16);
            const size_t r0 = ZSTD_decompressDCtx(dc, ref.data(), ref.size(), f.data(), f.size());
            for(size_t at = f.size()/2; at + 8 < f.size() && !damaged && !ZSTD_isError(r0); at++){
                f[at] ^= 0x04;
                const size_t r = ZSTD_decompressDCtx(dc, out.data(), out.size(), f.data(), f.size());
                if(!ZSTD_isError(r) && r == want && std::memcmp(out.data(), ref.data(), want)) damaged = true;
                else f[at] ^= 0x04;
            }
            ZSTD_freeDCtx(dc);
        };
        const bool made = writeZstdChecksummed(good, s, data, [](uint64_t, uint32_t, std::vector<uint8_t>&){}) &&
                          writeZstdChecksummed(bad, s, data, damage) && damaged;
        if(!made){ std::printf("FAIL  could not write the checksummed zstd files\n"); failures++; }
        else{
            // (in strict mode the read fails, as it goes to the CPU reader; without nvCOMP the host decodes it)
            if(haveNv) mustFail(good, {}, s.x*s.y*s.z*2, "would have been read on the CPU (CPPTIFF_GPU_TEST_NO_CPU)", "zstd frames with a checksum (strict)");
            strict(false);
            compare({good}, {{}}, false, "zstd frames with a checksum");
            compare({bad}, {{}}, false, "zstd frame with a checksum, damaged where it still decodes", true);
            mustFail(bad, {}, s.x*s.y*s.z*2, "could not be read", "zstd frame with a checksum, damaged where it still decodes");
            strict(true);
            strictAlone(good, false, "zstd frames with a checksum");
            strictAlone(bad, true, "zstd frame with a checksum, damaged where it still decodes");
        }
        std::remove(good.c_str());
        std::remove(bad.c_str());
    }

    // Compressed strips whose byte counts claim more than any encoder makes of them, inside the file (a damaged count of
    // 40 GB in a file of 50 GB sized the read's parts and staging from it, and the read failed for want of memory): 3
    // times the strip and 1 MB more, the file padded to hold it; decoded on the host as libtiff decodes them, which
    // reads them as the CPU does (strict mode allows that)
    for(uint16_t comp : {(uint16_t)COMPRESSION_ZSTD, (uint16_t)COMPRESSION_ADOBE_DEFLATE, (uint16_t)COMPRESSION_LZW}){
        const Spec s{64, 64, 3, 1, 16, 1, comp, PREDICTOR_NONE, 16, 0, false, false};
        const std::string path = fileFor(s);
        const uint64_t decoded = s.rps*s.x*2, claim = 3*decoded + ((uint64_t)1 << 20);
        TIFF* tif = TIFFOpen(path.c_str(), "r");
        uint64_t at = 0;
        if(tif){ TIFFSetDirectory(tif, 1); at = TIFFGetStrileOffset(tif, 2); TIFFClose(tif); }
        std::vector<uint8_t> f = readFile(path);
        bool made = at && !f.empty();
        if(made && f.size() < at + claim) f.resize(at + claim, 0);
        made = made && writeFile(path, f) && patchTag(path, 1, TIFFTAG_STRIPBYTECOUNTS, 2, claim);
        const std::string label = std::string("a ") + (comp == COMPRESSION_ZSTD ? "zstd" : comp == COMPRESSION_LZW ? "LZW" : "deflate") +
                                  " strip claiming 3 times its size and 1 MB";
        if(!made){ std::printf("FAIL  could not make %s\n", label.c_str()); failures++; }
        else for(bool flip : {false, true}) compare({path}, {{}}, flip, label + (flip ? " flip" : ""));
        std::remove(path.c_str());
    }

    }  // (!sound)

    // CPPTIFF_GPU_TIMEOUT times the call's own GPU work only: a read and a write on a stream where a kernel spins for 4 s
    // first, with a timeout of 1 s, succeed (the clock started at the call: the read failed after 1 s, its buffers were
    // set aside while its work still ran, and that work then wrote into memory the caller had handed on); and a read
    // whose own work takes longer than the timeout fails with the fixed text, its buffers set aside
    if(!onlyDamaged){
        static const char* spinPtx =
            ".version 7.0\n.target sm_70\n.address_size 64\n"
            ".visible .entry ct_test_spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n"
            " ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        CUstream st = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, spinPtx, 0, nullptr, nullptr), "cuModuleLoadDataEx (spin)");
        ck(A->cuModuleGetFunction(&spin, mod, "ct_test_spin"), "cuModuleGetFunction (spin)");
        ck(A->cuStreamCreate(&st, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
        auto spinFor = [&](double seconds){
            unsigned long long ns = (unsigned long long)(seconds*1e9);
            void* args[] = {&ns};
            ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, st, args, nullptr), "cuLaunchKernel (spin)");
        };
        const Spec s{512, 512, 8, 1, 16, 1, COMPRESSION_LZW, PREDICTOR_HORIZONTAL, 16, 0, false, false};
        const std::vector<uint8_t> data = make(s);
        const std::string path = dir + "/gpu_spin_" + std::to_string(fileNo++) + ".tif";
        const uint64_t bytes = data.size();
        if(!writeStack(path, s, data)){ std::printf("FAIL  could not write the spin test's file\n"); failures++; }
        else{
            setEnv("CPPTIFF_GPU_TIMEOUT", "1");
            total++;
            CUdeviceptr d = 0;
            ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
            ck(A->cuMemsetD8Async(d, 0xab, bytes, nullptr), "cuMemsetD8Async");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            spinFor(4);
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            const uint8_t r = gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)d}}, false, st, 4, err);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::vector<uint8_t> back(bytes);
            ck(A->cuMemcpyDtoHAsync(back.data(), d, bytes, st), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(st), "cuStreamSynchronize");
            if(r || back != data){ std::printf("FAIL  read after a 4 s kernel on its stream, timeout 1 s: %s\n", r ? err.c_str() : "different data"); failures++; }
            else std::printf("ok    read after a 4 s kernel on its stream, timeout 1 s: %.2f s, the data\n", sec);
            // (the write: the data made, by a copy, after a 4 s kernel on the stream)
            total++;
            ck(A->cuMemsetD8Async(d, 0, bytes, st), "cuMemsetD8Async");
            ck(A->cuStreamSynchronize(st), "cuStreamSynchronize");
            spinFor(4);
            ck(A->cuMemcpyHtoDAsync(d, data.data(), bytes, st), "cuMemcpyHtoDAsync");
            const std::string pw = dir + "/gpu_spin_w.tif";
            const uint8_t rw = gpuWriteTiff(pw.c_str(), (void*)(uintptr_t)d, s.x, s.y, s.z, 16, 1, SAMPLEFORMAT_UINT, "zstd", "w", false, 0, st, 4, err);
            ck(A->cuStreamSynchronize(st), "cuStreamSynchronize");
            TiffInfo wi;
            std::vector<uint8_t> wb(bytes);
            const bool wgood = !rw && !getTiffInfo(pw.c_str(), wi) && readTiffParallelInfo(pw.c_str(), wi, wb.data(), 0, {}) && wb == data;
            if(!wgood){ std::printf("FAIL  write after a 4 s kernel on its stream, timeout 1 s: %s\n", rw ? err.c_str() : "different data"); failures++; }
            else std::printf("ok    write after a 4 s kernel on its stream, timeout 1 s: the data\n");
            std::remove(pw.c_str());
            // (the read's own work longer than the timeout: one part of 64 MB, a timeout of 1 ms)
            const Spec b{2048, 2048, 8, 1, 16, 1, COMPRESSION_LZW, PREDICTOR_HORIZONTAL, 16, 0, false, false};
            const std::string pb = fileFor(b);
            const uint64_t bb = b.x*b.y*b.z*2;
            CUdeviceptr db = 0;
            ck(A->cuMemAlloc(&db, bb), "cuMemAlloc");
            setEnv("CPPTIFF_GPU_TIMEOUT", "0.001");
            total++;
            const uint8_t rt = gpuReadTiff({GpuTiffRead{pb, {}, (void*)(uintptr_t)db}}, false, nullptr, 4, err);
            setEnv("CPPTIFF_GPU_TIMEOUT", nullptr);
            const std::string want = CPPTIFF_GPU_ERROR_PREFIX "the GPU did not finish this read within CPPTIFF_GPU_TIMEOUT (0.001 s); its work may still write into out";
            if(!rt || err.compare(0, want.size(), want) || err.find("set aside") == std::string::npos){
                std::printf("FAIL  read whose own GPU work outlasts a timeout of 1 ms: %s\n", rt ? err.c_str() : "did not fail"); failures++;
            }
            else std::printf("ok    read whose own GPU work outlasts a timeout of 1 ms: %s\n", err.c_str());
            // (its work may still be running: the memory kept until it must have ended)
            std::this_thread::sleep_for(std::chrono::seconds(3));
            A->cuMemFree(db);
            compare({pb}, {{}}, false, "the read after a timed-out read");
            std::remove(pb.c_str());
            setEnv("CPPTIFF_GPU_TIMEOUT", nullptr);

            // Work set aside after a timeout that may still run, against a kernel that holds every SM (32 blocks of 64
            // threads a multiprocessor) on a stream of its own, so that the reads' and writes' kernels cannot start.
            // While it may run, every GPU read and write in that context fails at once, touching no GPU memory (a free
            // waits for the GPU's work, and the work may never end), on any stream, and gpuReleaseTiffBuffers frees
            // nothing in that context and returns at once; the caller's own work on its stream is not held up (the read's work was on the slots'
            // streams); a call already under way when another times out ends on its own clock; once the work has
            // ended, calls work again and gpuReleaseTiffBuffers frees every buffer. Writes are flipXY zstd writes, whose
            // gather kernel waits behind the kernel with nvCOMP and without it.
            int sms = 1;
            {
                CUdevice dv = 0;
                ck(A->cuCtxGetDevice(&dv), "cuCtxGetDevice");
                A->cuDeviceGetAttribute(&sms, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, dv);
            }
            CUstream hog = nullptr, sa = nullptr, sb = nullptr, bl = nullptr;
            ck(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
            ck(A->cuStreamCreate(&sa, 1), "cuStreamCreate");
            ck(A->cuStreamCreate(&sb, 1), "cuStreamCreate");
            ck(A->cuStreamCreate(&bl, 0), "cuStreamCreate");
            auto hogFor = [&](double seconds){
                unsigned long long ns = (unsigned long long)(seconds*1e9);
                void* args[] = {&ns};
                ck(A->cuLaunchKernel(spin, 32*(unsigned)sms, 1, 1, 64, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel (hog)");
            };
            auto since = [](std::chrono::steady_clock::time_point t0){ return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
            auto mayRun = [](const std::string &e){
                return e.find("its work may still write into out") != std::string::npos || e.find("its work may still read the data") != std::string::npos;
            };
            // (a failure of the GPU path: CPPTIFF_GPU_ERROR_PREFIX first)
            const std::string lostText = CPPTIFF_GPU_ERROR_PREFIX "the GPU is still running the work of an earlier call that timed out, so GPU reads and "
                                         "writes cannot run until it ends";
            const std::string writePrefix = CPPTIFF_GPU_ERROR_PREFIX "GPU write of \"";
            // (a read's error is the text; a write's says which file first: "GPU: GPU write of "<file>": the GPU is ...")
            auto failsAtOnce = [&](uint8_t r, const std::string &e, double sec){
                const bool said = e.find(lostText) == 0 ||
                                  (e.rfind(writePrefix, 0) == 0 && e.find(lostText.substr(std::strlen(CPPTIFF_GPU_ERROR_PREFIX))) != std::string::npos);
                return r && said && !mayRun(e) && sec < 0.1;
            };
            auto syncAll = [&](){ for(CUstream x : {hog, sa, sb, bl, st, (CUstream)nullptr}) ck(A->cuStreamSynchronize(x), "cuStreamSynchronize"); };
            auto readInto = [&](CUdeviceptr out, CUstream on, std::string &e){
                return gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, false, on, 4, e);
            };
            auto right = [&](CUdeviceptr out, CUstream on){
                std::vector<uint8_t> back(bytes);
                ck(A->cuMemcpyDtoHAsync(back.data(), out, bytes, on), "cuMemcpyDtoHAsync");
                ck(A->cuStreamSynchronize(on), "cuStreamSynchronize");
                return back == data;
            };
            const std::string pw2 = dir + "/gpu_lost_w.tif";
            // (a flipXY zstd write of from as (y, x, z) = (s.x, s.y, s.z), and whether the file reads back as from)
            auto writeFrom = [&](CUdeviceptr from, CUstream on, std::string &e){
                return gpuWriteTiff(pw2.c_str(), (void*)(uintptr_t)from, s.y, s.x, s.z, 16, 1, SAMPLEFORMAT_UINT, "zstd", "w", true, 0, on, 4, e);
            };
            auto writtenRight = [&](){
                TiffInfo wi;
                std::vector<uint8_t> wb(bytes);
                return !getTiffInfo(pw2.c_str(), wi) && readTiffParallelInfo(pw2.c_str(), wi, wb.data(), 1, {}) && wb == data;
            };
            std::vector<CUdeviceptr> keptOuts;
            auto newOut = [&](uint64_t n){ CUdeviceptr p = 0; ck(A->cuMemAlloc(&p, n), "cuMemAlloc"); keptOuts.push_back(p); return p; };
            std::vector<uint8_t> hostBytes(4096, 7);
            // (a failure after part 1's GPU work was queued, CPPTIFF_GPU_TEST_FAIL=part:1 with parts of 1 MB, while the
            // kernel holds the GPU, so that the wait for the parts' work, with a limit of 1 s, then times out: the error
            // is a failure of the GPU path, its prefix once in front, then the timeout's words, then the failure's)
            {
                total++;
                const CUdeviceptr pd = newOut(bytes);
                syncAll();
                hogFor(4);
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                setEnv("CPPTIFF_GPU_PART_MAX_MB", "1");
                setEnv("CPPTIFF_GPU_TEST_FAIL", "part:1");
                setEnv("CPPTIFF_GPU_TIMEOUT", "1");
                std::string err;
                const uint8_t r = readInto(pd, sa, err);
                setEnv("CPPTIFF_GPU_TIMEOUT", nullptr);
                setEnv("CPPTIFF_GPU_TEST_FAIL", nullptr);
                setEnv("CPPTIFF_GPU_PART_MAX_MB", nullptr);
                const std::string p = CPPTIFF_GPU_ERROR_PREFIX;
                const bool ok = r && err.rfind(p + "the GPU did not finish this read", 0) == 0 && err.find(p, p.size()) == std::string::npos &&
                                err.find("CPPTIFF_GPU_TEST_FAIL") != std::string::npos;
                if(!ok){ std::printf("FAIL  a failure at part:1 whose wait then times out: %s\n", r ? err.c_str() : "it worked"); failures++; }
                else std::printf("ok    a failure at part:1 whose wait then times out: %s\n", err.substr(0, 140).c_str());
                syncAll();
                std::string e;
                const auto t1 = std::chrono::steady_clock::now();
                while(readInto(pd, sa, e) && e.find(lostText) == 0 && since(t1) < 60) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                syncAll();
            }
            // (two reads at once timed out together, the second on slots made while the kernel fills the GPU, and then
            // the caller's copy on the legacy default stream: cpp-zarr measured it waiting for the kernel with nvCOMP,
            // on an A100. Reported here, not checked: zstd reads, with nvCOMP)
            if(haveNv){
                const Spec zs{512, 512, 8, 1, 16, 1, COMPRESSION_ZSTD, PREDICTOR_NONE, 16, 0, false, false};
                const std::string pz = fileFor(zs);
                const CUdeviceptr z1 = newOut(bytes), z2 = newOut(bytes), z3 = newOut(bytes);
                syncAll();
                hogFor(10);
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                setEnv("CPPTIFF_GPU_TIMEOUT", "1");
                std::string e1, e2;
                std::thread t2([&](){ gpuReadTiff({GpuTiffRead{pz, {}, (void*)(uintptr_t)z2}}, false, sb, 4, e2); });
                gpuReadTiff({GpuTiffRead{pz, {}, (void*)(uintptr_t)z1}}, false, sa, 4, e1);
                t2.join();
                setEnv("CPPTIFF_GPU_TIMEOUT", nullptr);
                const auto t0 = std::chrono::steady_clock::now();
                ck(A->cuMemcpyHtoDAsync(z3, hostBytes.data(), hostBytes.size(), nullptr), "cuMemcpyHtoDAsync");
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                const double sec = since(t0);
                std::printf("note  two zstd reads timed out together (%s; %s), slots made under the kernel: the caller's copy on the legacy "
                            "default stream then took %.3f s\n", mayRun(e1) ? "may still run" : e1.substr(0, 60).c_str(),
                            mayRun(e2) ? "may still run" : e2.substr(0, 60).c_str(), sec);
                syncAll();
                // (the set-aside work ends once the kernel has: retried while it runs, for at most 60 s)
                std::string e;
                const auto t1 = std::chrono::steady_clock::now();
                while(readInto(z3, sa, e) && e.find(lostText) == 0 && since(t1) < 60) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                syncAll();
                std::remove(pz.c_str());
            }
            // (four read slots, made by two reads at once from two threads before the kernel, as the two reads below
            // take: see the note above)
            {
                std::string e1, e2;
                const CUdeviceptr w2 = newOut(bytes);
                std::thread t2([&](){ readInto(w2, sb, e2); });
                readInto(d, sa, e1);
                t2.join();
                syncAll();
            }
            for(const bool legacy : {false, true}){
                const CUstream first = legacy ? nullptr : sa;
                const std::string on = legacy ? "the legacy default stream" : "stream A";
                // (the outputs made before the kernel: an allocation could wait behind it)
                const CUdeviceptr o1 = newOut(bytes), o2 = newOut(bytes), o3 = newOut(2*bytes), src = newOut(bytes);
                ck(A->cuMemcpyHtoDAsync(src, data.data(), bytes, nullptr), "cuMemcpyHtoDAsync");
                syncAll();
                hogFor(10);
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                setEnv("CPPTIFF_GPU_TIMEOUT", "1");
                std::string err;
                total += 2;
                // (a second read on the same stream from another thread, started 0.3 s after the first, before it times
                // out: under way then, it ends on its own clock, never waiting for the first's work)
                auto t0 = std::chrono::steady_clock::now();
                uint8_t r2 = 0;
                std::string err2;
                double sec2 = 0;
                std::thread second([&](){
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));
                    const auto u0 = std::chrono::steady_clock::now();
                    r2 = readInto(o3, first, err2);
                    sec2 = since(u0);
                });
                uint8_t r = readInto(o1, first, err);
                double sec = since(t0);
                second.join();
                if(!r || !mayRun(err) || sec > 3){ std::printf("FAIL  read on %s behind a full GPU, timeout 1 s: %.2f s, %s\n", on.c_str(), sec, r ? err.c_str() : "it worked"); failures++; }
                else std::printf("ok    read on %s behind a full GPU, timeout 1 s: timed out after %.2f s\n", on.c_str(), sec);
                if(!r2 || sec2 > 3 || (!mayRun(err2) && err2.find(lostText) != 0)){
                    std::printf("FAIL  a read on %s from another thread, under way as the first timed out: %.2f s, %s\n", on.c_str(), sec2, r2 ? err2.c_str() : "it worked");
                    failures++;
                }
                else std::printf("ok    a read on %s from another thread, under way as the first timed out, ends on its own clock: %.2f s, %s\n",
                                 on.c_str(), sec2, err2.substr(0, 70).c_str());
                setEnv("CPPTIFF_GPU_TIMEOUT", nullptr);
                // (the caller's own work on its stream runs: a copy to the GPU, which needs no SM)
                total++;
                t0 = std::chrono::steady_clock::now();
                ck(A->cuMemcpyHtoDAsync(o2, hostBytes.data(), hostBytes.size(), first), "cuMemcpyHtoDAsync");
                ck(A->cuStreamSynchronize(first), "cuStreamSynchronize");
                sec = since(t0);
                if(sec > 0.5){ std::printf("FAIL  the caller's copy on %s after the timeout waited %.2f s\n", on.c_str(), sec); failures++; }
                else std::printf("ok    the caller's copy on %s after the timeout is done in %.3f s\n", on.c_str(), sec);
                total++;
                t0 = std::chrono::steady_clock::now();
                r = readInto(o2, first, err);
                sec = since(t0);
                if(!failsAtOnce(r, err, sec)){ std::printf("FAIL  the next read on %s: %.3f s, %s\n", on.c_str(), sec, r ? err.c_str() : "it worked"); failures++; }
                else std::printf("ok    the next read on %s fails at once (%.4f s): %s\n", on.c_str(), sec, err.substr(0, 110).c_str());
                total++;
                t0 = std::chrono::steady_clock::now();
                r = readInto(o2, sb, err);
                sec = since(t0);
                if(!failsAtOnce(r, err, sec)){ std::printf("FAIL  a read on stream B: %.3f s, %s\n", sec, r ? err.c_str() : "it worked"); failures++; }
                else std::printf("ok    a read on stream B fails at once too (%.4f s)\n", sec);
                total++;
                t0 = std::chrono::steady_clock::now();
                r = gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)o3}, GpuTiffRead{path, {}, (void*)(uintptr_t)(o3 + bytes)}}, false, first, 4, err);
                sec = since(t0);
                if(!failsAtOnce(r, err, sec)){ std::printf("FAIL  a read of twice the data on %s: %.3f s, %s\n", on.c_str(), sec, r ? err.c_str() : "it worked"); failures++; }
                else std::printf("ok    a read of twice the data on %s fails at once (%.4f s)\n", on.c_str(), sec);
                total++;
                t0 = std::chrono::steady_clock::now();
                std::string werr;
                uint8_t w = writeFrom(src, first, werr);
                sec = since(t0);
                if(!failsAtOnce(w, werr, sec)){ std::printf("FAIL  a write on %s: %.3f s, %s\n", on.c_str(), sec, w ? werr.c_str() : "it worked"); failures++; }
                else std::printf("ok    a write on %s fails at once too (%.4f s)\n", on.c_str(), sec);
                total++;
                t0 = std::chrono::steady_clock::now();
                gpuReleaseTiffBuffers();
                sec = since(t0);
                if(sec > 0.1){ std::printf("FAIL  gpuReleaseTiffBuffers while the work runs: %.3f s\n", sec); failures++; }
                else std::printf("ok    gpuReleaseTiffBuffers while the work runs returns at once (%.4f s)\n", sec);
                ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
                // (once the kernel has ended, the set-aside work ends soon: retried while it runs, for at most 60 s)
                total++;
                t0 = std::chrono::steady_clock::now();
                do{
                    ck(A->cuMemsetD8Async(d, 0xab, bytes, sa), "cuMemsetD8Async");
                    r = readInto(d, sa, err);
                    if(r && err.find(lostText) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    else break;
                } while(since(t0) < 60);
                if(r || !right(d, sa)){ std::printf("FAIL  the read after the kernel ended: %s\n", r ? err.c_str() : "different data"); failures++; }
                else std::printf("ok    the read after the kernel ended works (%.2f s after it)\n", since(t0));
                total++;
                werr.clear();
                w = writeFrom(src, sa, werr);
                if(w || !writtenRight()){ std::printf("FAIL  the write after the kernel ended: %s\n", w ? werr.c_str() : "different data"); failures++; }
                else std::printf("ok    the write after the kernel ended works\n");
                syncAll();
            }
            // (no slot is set aside, and gpuReleaseTiffBuffers frees what a read and a write make again)
            {
                total++;
                gpuReleaseTiffBuffers();
                size_t free0 = 0, free1 = 0, free2 = 0, tot = 0;
                ck(A->cuMemGetInfo(&free0, &tot), "cuMemGetInfo");
                std::string e, we;
                const uint8_t r = readInto(d, sa, e), w = writeFrom(d, sa, we);
                syncAll();
                ck(A->cuMemGetInfo(&free1, &tot), "cuMemGetInfo");
                gpuReleaseTiffBuffers();
                ck(A->cuMemGetInfo(&free2, &tot), "cuMemGetInfo");
                const bool ok = !r && !w && free1 < free0 && free2 + ((size_t)4 << 20) >= free0;
                if(!ok){ std::printf("FAIL  after the kernel: read %s, write %s, free GPU memory %zu MiB, %zu MiB after a read and a write, %zu MiB "
                                     "after gpuReleaseTiffBuffers\n", r ? e.c_str() : "ok", w ? we.c_str() : "ok", free0 >> 20, free1 >> 20, free2 >> 20); failures++; }
                else std::printf("ok    after the kernel no slot is set aside, and gpuReleaseTiffBuffers frees what a read and a write make (%zu MiB)\n",
                                 (free2 - free1) >> 20);
            }
            // The read's and the write's GPU work goes on their slots' streams, after the work the caller queued before
            // the call on its stream: a kernel that spins 0.5 s and then sets out (or the data) on the caller's stream is
            // done before the read writes into out (before the write reads the data), on a non-blocking stream, on the
            // legacy default stream, and with the work on a blocking stream and the call on the legacy default stream
            {
                syncAll();
                const std::pair<CUstream, CUstream> cases[] = {{sb, sb}, {nullptr, nullptr}, {bl, nullptr}};
                const char* names[] = {"a non-blocking stream", "the legacy default stream", "a blocking stream, the call on the legacy default stream"};
                for(int k = 0; k < 3; k++){
                    const CUstream work = cases[k].first, call = cases[k].second;
                    unsigned long long ns = 500000000ull;
                    void* args[] = {&ns};
                    total++;
                    syncAll();
                    ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, work, args, nullptr), "cuLaunchKernel (spin)");
                    ck(A->cuMemsetD8Async(d, 0xab, bytes, work), "cuMemsetD8Async");
                    std::string e;
                    const uint8_t r = readInto(d, call, e);
                    syncAll();
                    if(r || !right(d, nullptr)){ std::printf("FAIL  stream order, a read, work on %s: %s\n", names[k], r ? e.c_str() : "out holds the caller's later bytes"); failures++; }
                    else std::printf("ok    stream order: a read after the caller's work on %s\n", names[k]);
                    total++;
                    ck(A->cuMemsetD8Async(d, 0x5a, bytes, nullptr), "cuMemsetD8Async");
                    syncAll();
                    ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, work, args, nullptr), "cuLaunchKernel (spin)");
                    ck(A->cuMemcpyHtoDAsync(d, data.data(), bytes, work), "cuMemcpyHtoDAsync");
                    std::string we;
                    const uint8_t w = writeFrom(d, call, we);
                    syncAll();
                    if(w || !writtenRight()){ std::printf("FAIL  stream order, a write, work on %s: %s\n", names[k], w ? we.c_str() : "it wrote the caller's earlier bytes"); failures++; }
                    else std::printf("ok    stream order: a write after the caller's work on %s\n", names[k]);
                }
            }
            std::remove(pw2.c_str());
            for(CUdeviceptr p : keptOuts) A->cuMemFree(p);
            A->cuMemFree(d);
        }
        std::remove(path.c_str());
    }

    // Without nvCOMP: zstd and deflate strips decoded on the host, but in strict mode such a read fails and says why;
    // LZW and uncompressed strips need no nvCOMP
    if(!haveNv){
        setEnv("CPPTIFF_GPU_STRICT", "1");
        for(uint16_t comp : {(uint16_t)COMPRESSION_ZSTD, (uint16_t)COMPRESSION_ADOBE_DEFLATE}){
            const Spec s{64, 48, 2, 1, 16, 1, comp, PREDICTOR_NONE, 16, 0, false, false};
            const std::string path = fileFor(s);
            mustFail(path, {}, s.x*s.y*s.z*2, "nvCOMP", std::string("no nvCOMP, strict, ") + (comp == COMPRESSION_ZSTD ? "zstd" : "deflate"));
            std::remove(path.c_str());
        }
        for(uint16_t comp : {(uint16_t)COMPRESSION_LZW, (uint16_t)COMPRESSION_NONE}){
            const Spec s{64, 48, 2, 1, 16, 1, comp, PREDICTOR_NONE, 16, 0, false, false};
            const std::string path = fileFor(s);
            compare({path}, {{}}, false, std::string("no nvCOMP, strict, ") + (comp == COMPRESSION_LZW ? "LZW" : "uncompressed"));
            std::remove(path.c_str());
        }
        setEnv("CPPTIFF_GPU_STRICT", nullptr);
    }

#ifndef _WIN32
    // A batch of 1,100 small files read by 16 threads with at most 512 files open: the read keeps few open (one a file
    // and thread until the call ended took more than the limit, and then the reads on the CPU failed too); one file,
    // whose zstd frames have bytes after them, is read on the CPU, which must open it
    if(!onlyDamaged){
        struct rlimit was{};
        getrlimit(RLIMIT_NOFILE, &was);
        std::vector<std::string> paths;
        std::vector<std::vector<uint64_t>> ranges;
        bool made = true;
        for(int i = 0; i < 1100 && made; i++){
            const uint16_t comp = i % 3 == 0 ? COMPRESSION_ZSTD : i % 3 == 1 ? COMPRESSION_LZW : COMPRESSION_NONE;
            const Spec s{24 + (uint64_t)(i % 5), 16, 4, 1, 16, 1, comp, PREDICTOR_NONE, 4, 0, false, false};
            const std::string p = dir + "/gpu_many_" + std::to_string(i) + ".tif";
            made = writeStack(p, s, make(s));
            paths.push_back(p);
            ranges.push_back(i % 7 == 0 ? std::vector<uint64_t>{1, 3} : std::vector<uint64_t>{});
        }
        // (file 500 rewritten with bytes after each zstd frame: see above; not in the sound mode)
        if(made && !sound){
            const Spec s{24, 16, 4, 1, 16, 1, COMPRESSION_ZSTD, PREDICTOR_NONE, 4, 0, false, false};
            const std::vector<uint8_t> d = make(s);
            const std::string tmp = dir + "/gpu_many_tmp.tif";
            made = writeStack(tmp, s, d);
            TIFF* in = made ? TIFFOpen(tmp.c_str(), "r") : nullptr;
            TIFF* out = in ? TIFFOpen(paths[500].c_str(), "w8l") : nullptr;
            made = in && out;
            for(uint64_t k = 0; made && k < s.z; k++){
                TIFFSetDirectory(in, (tdir_t)k);
                TIFFSetField(out, TIFFTAG_IMAGEWIDTH, (uint32_t)s.x);
                TIFFSetField(out, TIFFTAG_IMAGELENGTH, (uint32_t)s.y);
                TIFFSetField(out, TIFFTAG_BITSPERSAMPLE, (uint16_t)16);
                TIFFSetField(out, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1);
                TIFFSetField(out, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD);
                TIFFSetField(out, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
                TIFFSetField(out, TIFFTAG_ROWSPERSTRIP, s.rps);
                for(uint32_t i = 0; made && i < TIFFNumberOfStrips(in); i++){
                    std::vector<uint8_t> raw((size_t)TIFFGetStrileByteCount(in, i) + 4, 0x5a);
                    made = TIFFReadRawStrip(in, i, raw.data(), (tmsize_t)raw.size() - 4) == (tmsize_t)raw.size() - 4 &&
                           TIFFWriteRawStrip(out, i, raw.data(), (tmsize_t)raw.size()) == (tmsize_t)raw.size();
                }
                made = made && TIFFWriteDirectory(out);
            }
            if(in) TIFFClose(in);
            if(out) TIFFClose(out);
            std::remove(tmp.c_str());
        }
        if(!made){ std::printf("FAIL  could not write the 1,100 files\n"); failures++; }
        else{
            struct rlimit lim = was;
            lim.rlim_cur = std::min<rlim_t>(was.rlim_max, 512);
            if(setrlimit(RLIMIT_NOFILE, &lim)){ std::printf("FAIL  could not limit the open files to 512\n"); failures++; }
            else{
                strict(false);
                compare(paths, ranges, false, "1,100 files, 16 threads, 512 open files at most", false, 16);
                strict(true);
                // (all on the GPU: the file read on the CPU left out)
                std::vector<std::string> p2 = paths;
                std::vector<std::vector<uint64_t>> r2 = ranges;
                p2.erase(p2.begin() + 500);
                r2.erase(r2.begin() + 500);
                compare(p2, r2, true, "1,099 files, 16 threads, 512 open files at most, flip", false, 16);
                setrlimit(RLIMIT_NOFILE, &was);
            }
        }
        for(const std::string &p : paths) std::remove(p.c_str());
    }
#endif

    // Rows of more elements than a unit holds in 32 bits (2^31 RGB pixels: 6 GB), here a file claiming them: the read
    // goes to the CPU reader, and fails or reads as it does
    if(mode == "big"){
        const Spec s{64, 1, 1, 3, 8, 1, COMPRESSION_NONE, PREDICTOR_NONE, 1, 0, false, false};
        const std::string path = fileFor(s);
        if(path.empty() || !patchTag(path, 0, TIFFTAG_IMAGEWIDTH, 0, 0x80000000ull)){ std::printf("FAIL  could not make the wide file\n"); failures++; }
        else{
            TiffInfo info;
            bool cpuFails = getTiffInfo(path.c_str(), info) != 0;
            if(!cpuFails){
                std::vector<uint8_t> h(info.x*info.y*info.samples*(info.bits/8));
                cpuFails = !readTiffParallelInfo(path.c_str(), info, h.data(), 0, {});
            }
            strict(false);
            compare({path}, {{}}, false, "rows of 2^31 RGB pixels", cpuFails);
            strict(true);
        }
        std::remove(path.c_str());
    }

    // Strips that take more of nvCOMP's temporary memory than it names from their sizes (see writeShortMatches)
    if(haveNv && !onlyDamaged){
        const std::string ramp = dir + "/gpu_short_ramp.tif", dither = dir + "/gpu_short_colours.tif", many = dir + "/gpu_many_blocks.tif",
                          smooth = dir + "/gpu_short_smooth.tif", checked = dir + "/gpu_short_checked.tif";
        if(!writeShortMatches(ramp, 21, 0) || !writeShortMatches(dither, 16, 1024) || !writeShortMatches(many, 6, 0, true) ||
           !writeShortMatches(smooth, 3, -1)){
            std::printf("FAIL  could not write the zstd files of short matches\n");
            failures++;
        }
        else{
            // (a buffer kept from a smaller read, which holds what nvCOMP names for the larger one, but not what it takes)
            gpuReleaseTiffBuffers();
            compare({ramp}, {{0, 17}}, false, "zstd strips of short matches, 17 slices");
            compare({ramp}, {{}}, false, "zstd strips of short matches, 21 slices after 17");
            // (more than a buffer made a quarter larger than what nvCOMP names holds)
            gpuReleaseTiffBuffers();
            compare({dither}, {{}}, false, "zstd strips of 1,024 colours");
            // (twice what nvCOMP names)
            gpuReleaseTiffBuffers();
            compare({smooth}, {{}}, false, "zstd strips of 4 MiB in many blocks");
            // (the same in parts of a strip each, so that each part's own count is what it gets)
            gpuReleaseTiffBuffers();
            setEnv("CPPTIFF_GPU_PART_MAX_MB", "4");
            compare({smooth}, {{}}, false, "zstd strips of 4 MiB in many blocks, a part each");
            setEnv("CPPTIFF_GPU_PART_MAX_MB", nullptr);
            // (two reads in one batch; and one that takes little before one that takes much, with no buffer kept that would hold it)
            compare({dither, ramp}, {{0, 5}, {}}, false, "zstd strips of short matches of two files in one call");
            gpuReleaseTiffBuffers();
            compare({ramp, smooth}, {{0, 5}, {}}, false, "zstd strips of short matches and of 4 MiB in many blocks in one call");
            // (very many blocks that take little: nvCOMP decodes them)
            compare({many}, {{}}, false, "a zstd strip of 1,024 stored blocks among others");
            // (a file with a frame whose need is not known is read on the CPU, as the test hook takes them all for)
            setEnv("CPPTIFF_GPU_TEST_FAIL", "nvcount:1");
            mustFail(ramp, {}, (size_t)21*512*512*2, "would have been read on the CPU (CPPTIFF_GPU_TEST_NO_CPU)", "zstd frames whose need is not known (strict)");
            strict(false);
            compare({ramp}, {{}}, false, "zstd frames whose need is not known");
            strict(true);
            setEnv("CPPTIFF_GPU_TEST_FAIL", nullptr);
            {
                // (what a read says it needs is what its frames were counted to take, all files' of the call, after the first read already: ramp's
                // take up to a quarter more than nvCOMP names, which the read's own buffer holds; of smooth's beside ramp's, both files' count.
                // Looked at before the block is lent, so that nvCOMP is given no block too small)
                auto counted = [&](const std::string &file, const uint32_t slices, uint64_t &all) -> bool {
                    cpptiff_forecast::Work w;
                    bool ok = true;
                    TIFF* tif = TIFFOpen(file.c_str(), "r");
                    if(!tif) return false;
                    uint32_t z = 0;
                    do for(uint32_t i = 0; ok && i < TIFFNumberOfStrips(tif); i++){
                        std::vector<uint8_t> raw((size_t)TIFFGetStrileByteCount(tif, i));
                        ok = TIFFReadRawStrip(tif, i, raw.data(), (tmsize_t)raw.size()) == (tmsize_t)raw.size() &&
                             cpptiff_forecast::addFrame(w, raw.data(), raw.size(), (uint64_t)TIFFStripSize(tif));
                    }while(ok && ++z < slices && TIFFReadDirectory(tif));
                    TIFFClose(tif);
                    all += cpptiff_forecast::workBytes(w, 6000, 0) + w.stored + w.decoded;
                    return ok;
                };
                const size_t few = (size_t)5*512*512*2, twenty = (size_t)21*512*512*2, big = (size_t)3*512*4096*2;
                for(const bool two : {false, true}){
                    total++;
                    const std::string name = two ? "zstd strips of short matches and of 4 MiB in many blocks in one call, " : "zstd strips of short matches, 21 slices, ";
                    uint64_t all = 0;
                    bool ok = two ? counted(ramp, 5, all) && counted(smooth, 3, all) : counted(ramp, 21, all);
                    std::vector<GpuTiffRead> reads;
                    std::vector<std::vector<uint8_t>> want;
                    std::vector<CUdeviceptr> out;
                    for(const bool other : {false, true}){
                        if(other && !two) break;
                        const std::string &file = other ? smooth : ramp;
                        const std::vector<uint64_t> range = two && !other ? std::vector<uint64_t>{0, 5} : std::vector<uint64_t>{};
                        want.emplace_back(other ? big : two ? few : twenty);
                        TiffInfo info;
                        ok = ok && !getTiffInfo(file.c_str(), info) && readTiffParallelInfo(file.c_str(), info, want.back().data(), 0, range);
                        out.push_back(0);
                        ck(A->cuMemAlloc(&out.back(), want.back().size()), "cuMemAlloc");
                        reads.push_back(GpuTiffRead{file, range, (void*)(uintptr_t)out.back()});
                    }
                    uint64_t needed = 0;
                    for(const bool lends : {false, true}){
                        if(!ok) break;
                        gpuReleaseTiffBuffers();
                        GpuTiffScratch s;
                        CUdeviceptr block = 0;
                        if(lends){
                            ck(A->cuMemAlloc(&block, needed), "cuMemAlloc");
                            s.base = (void*)(uintptr_t)block;
                            s.bytes = needed;
                        }
                        for(size_t i = 0; i < out.size(); i++) ck(A->cuMemsetD8Async(out[i], 0xab, want[i].size(), nullptr), "cuMemsetD8Async");
                        std::string err;
                        ok = !gpuReadTiff(reads, false, nullptr, 4, err, &s);
                        for(size_t i = 0; ok && i < out.size(); i++){
                            std::vector<uint8_t> got(want[i].size());
                            ck(A->cuMemcpyDtoHAsync(got.data(), out[i], got.size(), nullptr), "cuMemcpyDtoHAsync");
                            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                            ok = got == want[i];
                        }
                        if(!ok) std::printf("FAIL  %s%s: %s\n", name.c_str(), lends ? "in a block of what the first read says it needs" : "lent nothing", err.empty() ? "wrong values" : err.c_str());
                        if(!lends) needed = s.needed;
                        else if(ok && (s.needed > needed || s.used < needed/100*95)){
                            std::printf("FAIL  %sin a block of what the first read says it needs, %llu bytes: %llu used, %llu needed\n", name.c_str(), (unsigned long long)needed, (unsigned long long)s.used, (unsigned long long)s.needed);
                            ok = false;
                        }
                        if(ok && !lends && needed < all){
                            std::printf("FAIL  %slent nothing: %llu bytes said to be needed, %llu counted\n", name.c_str(), (unsigned long long)needed, (unsigned long long)all);
                            ok = false;
                        }
                        if(block) A->cuMemFree(block);
                    }
                    if(!ok) failures++;
                    for(const CUdeviceptr o : out) A->cuMemFree(o);
                }
            }
#ifdef __linux__
            // (by whose count that memory is made, as the profile line says: an nvCOMP of a build that was tried counts as its
            // version in zstdwork.h's table, one that was not carefully)
            if(A->nvcompVersion == "5.3.0" || A->nvcompVersion == "6.0.0" || A->nvcompVersion == "6.1.0"){
                const std::string careful = "(carefully)";
                // (another package's build of the version has an id that is not in the table)
                const std::string as = A->nvcompBuild && !cpptiff_forecast::versionTried(A->nvcompNumber, A->nvcompBuild) ? careful :
                                       "(as version " + std::string(1, A->nvcompVersion[0]) + A->nvcompVersion[2] + "00)";
                const std::string log = dir + "/gpu_short_profile.txt";
                // (one read with the hook, and what its profile line says of the count)
                auto countedAs = [&](const char* hook, const std::string &want, const std::string &label, const std::vector<std::string> &paths = {},
                                     const std::string &from = "nvCOMP's memory for zstd"){
                    setEnv("CPPTIFF_GPU_TEST_FAIL", hook);
                    setEnv("CPPTIFF_GPU_PROFILE", "1");
                    std::fflush(stderr);
                    const int was = dup(2);
                    FILE* f = std::fopen(log.c_str(), "w");
                    if(f) dup2(fileno(f), 2);
                    if(paths.empty()) compare({ramp}, {{}}, false, label);
                    else compare(paths, std::vector<std::vector<uint64_t>>(paths.size()), false, label);
                    std::fflush(stderr);
                    dup2(was, 2);
                    close(was);
                    if(f) std::fclose(f);
                    setEnv("CPPTIFF_GPU_PROFILE", nullptr);
                    setEnv("CPPTIFF_GPU_TEST_FAIL", nullptr);
                    std::string text;
                    if((f = std::fopen(log.c_str(), "r"))){
                        char b[4096];
                        for(size_t n; (n = std::fread(b, 1, sizeof b, f)); ) text.append(b, n);
                        std::fclose(f);
                    }
                    total++;
                    const size_t at = text.find(from);
                    if(at == std::string::npos || text.find(want, at) == std::string::npos){
                        std::printf("FAIL  %s: the profile line says \"%s\", not \"%s\"\n", label.c_str(),
                                    at == std::string::npos ? text.c_str() : text.substr(at, 160).c_str(), want.c_str());
                        failures++;
                    }
                };
                gpuReleaseTiffBuffers();
                countedAs("nvcount:0", careful, "zstd strips of short matches, a build not tried");
                countedAs(nullptr, as, "zstd strips of short matches, the build as it is");
                // (beside a file whose frames are not given to nvCOMP, as these with a checksum, only that file is read on the CPU)
                const Spec few{200, 120, 3, 1, 16, 1, COMPRESSION_ZSTD, PREDICTOR_NONE, 40, 0, false, false};
                const std::vector<uint8_t> values = make(few);
                strict(false);
                if(writeZstdChecksummed(checked, few, values, [](uint64_t, uint32_t, std::vector<uint8_t>&){}))
                    for(const bool first : {false, true})
                        countedAs(nullptr, "; 1 read on the CPU instead", "zstd strips of a file the CPU reads and of one the GPU reads, in one call",
                                  first ? std::vector<std::string>{checked, ramp} : std::vector<std::string>{ramp, checked}, "cpp-tiff GPU read");
                else{ std::printf("FAIL  could not write the checksummed zstd file\n"); failures++; }
                strict(true);
                std::remove(log.c_str());
            }
#endif
            for(const std::string &file : {ramp, smooth}){
                // Its reads with memory lent, and short of it, as the Python wrapper makes them: one with a block that ends for want
                // of memory is made once more with none (what: where it was, for its FAIL line)
                const std::string name = file == ramp ? "zstd strips of short matches " : "zstd strips of 4 MiB in many blocks ";
                TiffInfo info;
                bool ok = !getTiffInfo(file.c_str(), info);
                const size_t bytes = ok ? info.x*info.y*info.z*2 : 0;
                std::vector<uint8_t> want(bytes), got(bytes);
                ok = ok && readTiffParallelInfo(file.c_str(), info, want.data(), 0, {});
                CUdeviceptr out = 0;
                ck(A->cuMemAlloc(&out, bytes), "cuMemAlloc");
                auto readRight = [&](GpuTiffScratch* lent, const std::string &what){
                    ck(A->cuMemsetD8Async(out, 0xab, bytes, nullptr), "cuMemsetD8Async");
                    std::string err;
                    uint8_t r = gpuReadTiff({GpuTiffRead{file, {}, (void*)(uintptr_t)out}}, false, nullptr, 4, err, lent);
                    if(r && lent && err.find("Not enough GPU memory for this read") != std::string::npos)
                        r = gpuReadTiff({GpuTiffRead{file, {}, (void*)(uintptr_t)out}}, false, nullptr, 4, err);
                    if(!r){
                        ck(A->cuMemcpyDtoHAsync(got.data(), out, bytes, nullptr), "cuMemcpyDtoHAsync");
                        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                    }
                    if(!r && !std::memcmp(got.data(), want.data(), bytes)) return true;
                    std::printf("FAIL  %s%s: %s\n", name.c_str(), what.c_str(), r ? err.c_str() : "wrong values");
                    return false;
                };
                // (a block lent of 60 to 240 % of what a read lent nothing says it needs, its frames counted: the caller learns
                // from it how much to lend)
                total++;
                GpuTiffScratch none;
                gpuReleaseTiffBuffers();
                ok = ok && readRight(&none, "lent nothing");
                if(file == smooth && ok){
                    cpptiff_forecast::Work w;
                    if(TIFF* tif = TIFFOpen(file.c_str(), "r")){
                        do for(uint32_t i = 0; ok && i < TIFFNumberOfStrips(tif); i++){
                            std::vector<uint8_t> raw((size_t)TIFFGetStrileByteCount(tif, i));
                            ok = TIFFReadRawStrip(tif, i, raw.data(), (tmsize_t)raw.size()) == (tmsize_t)raw.size() &&
                                 cpptiff_forecast::addFrame(w, raw.data(), raw.size(), (uint64_t)TIFFStripSize(tif));
                        }while(ok && TIFFReadDirectory(tif));
                        TIFFClose(tif);
                    }
                    const uint64_t counted = cpptiff_forecast::workBytes(w, 6000, 0);
                    if(!ok || counted < 5*bytes || none.needed < counted + bytes){
                        std::printf("FAIL  %slent nothing: %llu bytes said to be needed, %llu counted for nvCOMP alone\n", name.c_str(), (unsigned long long)none.needed, (unsigned long long)counted);
                        ok = false;
                    }
                }
                for(uint64_t percent = 60; percent <= 240 && ok; percent += file == ramp ? 5 : file == smooth ? 90 : 20){
                    gpuReleaseTiffBuffers();
                    GpuTiffScratch lent;
                    CUdeviceptr block = 0;
                    lent.bytes = none.needed/100*percent;
                    ck(A->cuMemAlloc(&block, lent.bytes), "cuMemAlloc");
                    lent.base = (void*)(uintptr_t)block;
                    ok = readRight(&lent, "in a lent block of " + std::to_string(percent) + " % of what the read says it needs");
                    A->cuMemFree(block);
                    // (a block that holds it all is what the read uses: no work memory made beside it)
                    if(ok && percent >= 100 && lent.used < none.needed/100*95){
                        std::printf("FAIL  %sin a lent block of %d %% of what the read says it needs: %llu bytes of it used, %llu needed\n", name.c_str(), (int)percent, (unsigned long long)lent.used, (unsigned long long)none.needed);
                        ok = false;
                    }
                }
                // (the same in parts of a strip each, two in the block at a time, one from its start and one from its end)
                if(file == smooth && ok){
                    setEnv("CPPTIFF_GPU_PART_MAX_MB", "4");
                    GpuTiffScratch some, lent;
                    gpuReleaseTiffBuffers();
                    ok = readRight(&some, "in parts, lent nothing");
                    gpuReleaseTiffBuffers();
                    CUdeviceptr block = 0;
                    lent.bytes = some.needed;
                    ck(A->cuMemAlloc(&block, lent.bytes), "cuMemAlloc");
                    lent.base = (void*)(uintptr_t)block;
                    ok = ok && readRight(&lent, "in parts, in a lent block of what they need");
                    A->cuMemFree(block);
                    if(ok && lent.used < some.needed/100*95){
                        std::printf("FAIL  %sin parts, in a lent block of what they need: %llu bytes of it used, %llu needed\n", name.c_str(), (unsigned long long)lent.used, (unsigned long long)some.needed);
                        ok = false;
                    }
                    // (a block that holds two parts as nvCOMP names their work memory, or one as its frames need it, and 4 MiB free
                    // beside it: the part that finds no room to grow beside the other is tried again, alone in the block)
                    if(ok){
                        gpuReleaseTiffBuffers();
                        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                        GpuTiffScratch tight;
                        tight.bytes = some.needed/100*62;
                        ck(A->cuMemAlloc(&block, tight.bytes), "cuMemAlloc");
                        tight.base = (void*)(uintptr_t)block;
                        size_t freeB = 0, all = 0;
                        ck(A->cuMemGetInfo(&freeB, &all), "cuMemGetInfo");
                        CUdeviceptr hold = 0;
                        if(freeB > ((size_t)6 << 20) && A->cuMemAlloc(&hold, freeB - ((size_t)4 << 20))) hold = 0;
                        strict(false);
                        std::string err;
                        ck(A->cuMemsetD8Async(out, 0xab, bytes, nullptr), "cuMemsetD8Async");
                        const uint8_t r = hold ? gpuReadTiff({GpuTiffRead{file, {}, (void*)(uintptr_t)out}}, false, nullptr, 4, err, &tight) : 1;
                        strict(true);
                        if(!r){
                            ck(A->cuMemcpyDtoHAsync(got.data(), out, bytes, nullptr), "cuMemcpyDtoHAsync");
                            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                        }
                        ok = !r && !std::memcmp(got.data(), want.data(), bytes) && tight.used >= some.needed/100*45;
                        if(!ok) std::printf("FAIL  %sin parts, in a lent block with no room to grow and a full GPU: %s (%llu bytes of %llu used, %llu needed)\n", name.c_str(),
                                            !hold ? "the GPU could not be filled" : r ? err.c_str() : "wrong values, or the block not used", (unsigned long long)tight.used, (unsigned long long)tight.bytes, (unsigned long long)tight.needed);
                        if(hold) A->cuMemFree(hold);
                        A->cuMemFree(block);
                    }
                    setEnv("CPPTIFF_GPU_PART_MAX_MB", nullptr);
                }
                if(!ok) failures++;
                // (short of GPU memory, where the buffers are made of just what is asked: 60 amounts of free memory (fewer
                // for the files after the first, and 3 for the one of 4 MiB strips, whose reads take seconds), from 9 times the read's bytes down, on the GPU or the CPU as the library decides; at the odd ones a block is lent of
                // what the read needs or of most of what there is)
                total++;
                strict(false);
                ok = none.needed > 0;
                for(size_t step = 60; step > 0 && ok; step -= file == ramp ? 1 : file == smooth ? 20 : 5){
                    gpuReleaseTiffBuffers();
                    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                    size_t freeB = 0, all = 0;
                    ck(A->cuMemGetInfo(&freeB, &all), "cuMemGetInfo");
                    const size_t leave = bytes/60*9*step;
                    CUdeviceptr hold = 0, block = 0;
                    if(freeB > leave + ((size_t)4 << 20) && A->cuMemAlloc(&hold, freeB - leave)) hold = 0;
                    GpuTiffScratch lent;
                    if(step % 2){
                        lent.bytes = std::min<uint64_t>(none.needed, leave/10*9);
                        if(A->cuMemAlloc(&block, lent.bytes)) block = 0;
                        lent.base = (void*)(uintptr_t)block;
                        if(!block) lent.bytes = 0;
                    }
                    ok = readRight(step % 2 ? &lent : nullptr, "with " + std::to_string(leave >> 20) + " MiB of GPU memory free" + (block ? ", most of it lent" : ""));
                    if(block) A->cuMemFree(block);
                    if(hold) A->cuMemFree(hold);
                }
                A->cuMemFree(out);
                if(!ok) failures++;
                strict(true);
            }
        }
        for(const std::string &f : {ramp, dither, many, smooth, checked}) std::remove(f.c_str());
    }

    // A strip that decodes to almost 4 GB (65536 x 65535 bytes, LZW), more than the GPU's LZW decoder takes (its byte
    // counts are 32-bit): decoded on the host, as the CPU reads it
    if(mode == "big"){
        const Spec s{65536, 65535, 1, 1, 8, 1, COMPRESSION_LZW, PREDICTOR_NONE, 65535, 0, false, false};
        std::vector<uint8_t> d(s.x*s.y);
        for(uint64_t i = 0; i < d.size(); i++) d[i] = (uint8_t)((i >> 16)*7 + (i & 0xFF)/64);
        const std::string path = dir + "/gpu_big_lzw.tif";
        if(!writeStack(path, s, d)){ std::printf("FAIL  could not write the 4 GB strip\n"); failures++; }
        else{
            std::vector<uint8_t>().swap(d);
            compare({path}, {{}}, false, "a strip of 4 GB less 64 KB, LZW");
        }
        std::remove(path.c_str());
    }

    if(failures){
        std::printf("%d of %d GPU reads FAILED\n", failures, total);
        return 1;
    }
    std::printf("%d/%d GPU reads match the CPU's\n", total, total);
    return 0;
}
