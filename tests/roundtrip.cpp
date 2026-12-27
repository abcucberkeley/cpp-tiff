// Minimal smoke test for the cpp-tiff library: write small random volumes, read
// them back, and check the bytes survive the round trip. Covers every bit depth /
// sample format and each compression, plus the XY-flip reader (MATLAB layout).
//
// Exits 0 if every case passes, 1 otherwise, so CTest reports pass/fail.
// Usage: roundtripTest [output_dir]   (defaults to the current directory)
//
// Progress is written (flushed) to stderr before each operation so that if a
// build segfaults, the CTest log shows exactly which step/dtype/compression died.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <omp.h>
#ifndef _WIN32
#include <csignal>
#include <dirent.h>
#include <pwd.h>
#include <atomic>
#include <fcntl.h>
#include <spawn.h>
#include <thread>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <sys/wait.h>
extern char** environ;
#endif

#include "parallelreadtiff.h"
#include "parallelwritetiff.h"
#include "helperfunctions.h"
#include "tiffio.h"
#include "tifftag.h"
#ifdef _WIN32
#include <codecvt>
#include <locale>
#endif

// The test's own files, by UTF-8 path, as the library takes paths: on Windows through the wide-character API
// (converted here, independently of the library), so that a file the library wrote under a name in another
// script is found only where that name says
static FILE* openUtf8(const std::string& path, const char* mode){
#ifdef _WIN32
    std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> utf16;
    return _wfopen(utf16.from_bytes(path).c_str(), utf16.from_bytes(mode).c_str());
#else
    return std::fopen(path.c_str(), mode);
#endif
}

// Files that another program replaces while the library reads them (Linux): this program's own open(), which the library
// calls too, gives for each open of swapName the file that swapPattern says, as if one had been renamed to it just before.
// (Under labels of their own, since <fcntl.h> may define open as an inline function.)
#ifdef __linux__
#include <cstdarg>
#include <sys/syscall.h>
static const char* swapName = nullptr;          // (null: every open as asked)
static std::vector<std::string> swapPattern;    // (the file of each open in turn; the last one's for those after it)
static std::atomic<int> swapOpens{0};
static void openMet();
static long openFor(const char* path, const int flags, const unsigned mode){
    openMet();
    if(swapName && !std::strcmp(path, swapName)) path = swapPattern[std::min<size_t>((size_t)swapOpens++, swapPattern.size() - 1)].c_str();
    return syscall(SYS_openat, AT_FDCWD, path, flags, mode);
}
extern "C" int openOfTest(const char* path, int flags, ...) __asm__("open");
extern "C" int open64OfTest(const char* path, int flags, ...) __asm__("open64");
extern "C" int openOfTest(const char* path, int flags, ...){
    va_list a;
    va_start(a, flags);
    const unsigned mode = va_arg(a, unsigned);
    va_end(a);
    return (int)openFor(path, flags, mode);
}
extern "C" int open64OfTest(const char* path, int flags, ...){
    va_list a;
    va_start(a, flags);
    const unsigned mode = va_arg(a, unsigned);
    va_end(a);
    return (int)openFor(path, flags | O_LARGEFILE, mode);
}

// And read(), by which libtiff reads: while cutReads is set, the reads from the cutFrom-th to before the cutTo-th, and those from
// the cutAgain-th on at or behind the byte cutBehind, meet the end of the file, as when another program cuts it short, fills it and cuts it again;
// or they read zeros (zerosFirst, zerosAgain), as while that program has made the file's space, but not written its bytes yet.
// cutSecond: the reads are counted from the file's second open on, and those before it at or behind that byte meet the end.
static bool cutReads = false;   // (one thread reads then)
static long readsMet = 0, cutFrom = 0, cutTo = 0, cutAgain = 0;
static off_t cutBehind = 0;
static bool zerosFirst = false, zerosAgain = false;
static int opensMet = 0;
static off_t cutSecond = 0;
static void openMet(){ if(cutReads && ++opensMet == 2 && cutSecond) readsMet = 0; }
extern "C" ssize_t readOfTest(int fd, void* b, size_t n) __asm__("read");
extern "C" ssize_t readOfTest(int fd, void* b, size_t n){
    if(cutReads && fd > 2 && cutSecond && opensMet < 2){
        if(lseek(fd, 0, SEEK_CUR) >= cutSecond) return 0;
    }
    else if(cutReads && fd > 2){
        const long r = readsMet++;
        const bool first = r >= cutFrom && r < cutTo;
        if(first || (r >= cutAgain && lseek(fd, 0, SEEK_CUR) >= cutBehind)){
            if(!(first ? zerosFirst : zerosAgain)) return 0;
            const ssize_t got = syscall(SYS_read, fd, b, n);
            if(got > 0) std::memset(b, 0, (size_t)got);
            return got;
        }
    }
    return syscall(SYS_read, fd, b, n);
}
#endif

struct Case { const char* name; uint64_t bits; uint16_t sampleFormat; };

static void step(const char* name, const char* comp, const char* what){
    std::fprintf(stderr, "  [%s/%s] %s\n", name, comp, what);
    std::fflush(stderr);
}

// ---- ImageJ-format fixture writer -----------------------------------------
// A single-IFD TIFF describing slice 0, every slice's raw data contiguous after
// it, and an ImageJ description carrying images=Z -- the layout ImageJ's fast
// save produces, which the library reads through its ImageJ path. The library's
// own writer cannot produce this layout, so the test writes it by hand. Fields
// are emitted byte-by-byte so both byte orders can be produced on any host.
static void ijPut16(std::vector<uint8_t>& v, uint16_t s, bool be){
    if(be){ v.push_back((uint8_t)(s >> 8)); v.push_back((uint8_t)s); }
    else  { v.push_back((uint8_t)s); v.push_back((uint8_t)(s >> 8)); }
}
static void ijPut32(std::vector<uint8_t>& v, uint32_t l, bool be){
    if(be) for(int i = 3; i >= 0; i--) v.push_back((uint8_t)(l >> (8*i)));
    else   for(int i = 0; i <  4; i++) v.push_back((uint8_t)(l >> (8*i)));
}
static void ijEntry(std::vector<uint8_t>& v, uint16_t tag, uint16_t typ, uint32_t cnt, bool be){
    ijPut16(v, tag, be); ijPut16(v, typ, be); ijPut32(v, cnt, be);
}
static bool writeImageJTiff(const std::string& path, const uint8_t* data,
                            uint64_t x, uint64_t y, uint64_t z,
                            uint64_t spp, uint64_t bits, bool bigEndian){
    const uint64_t es = bits/8;
    std::string desc = "ImageJ=1.11a\nimages=" + std::to_string(z) +
                       "\nslices=" + std::to_string(z) + "\n";
    desc.push_back('\0');
    if(desc.size() % 2) desc.push_back('\0');

    const uint32_t nEntries = 11;
    const uint32_t auxOff = 8 + 2 + nEntries*12 + 4;
    const uint32_t bpsLen = (spp > 1) ? (uint32_t)(spp*2) : 0;
    const uint32_t descOff = auxOff + bpsLen;
    uint32_t pixOff = descOff + (uint32_t)desc.size();
    pixOff += pixOff % 2;

    std::vector<uint8_t> v;
    v.push_back(bigEndian ? 'M' : 'I'); v.push_back(bigEndian ? 'M' : 'I');
    ijPut16(v, 42, bigEndian); ijPut32(v, 8, bigEndian);
    ijPut16(v, nEntries, bigEndian);
    // A SHORT value sits in the first two bytes of the 4-byte value field.
    auto shortVal = [&](uint16_t s){ ijPut16(v, s, bigEndian); v.push_back(0); v.push_back(0); };
    auto longVal  = [&](uint32_t l){ ijPut32(v, l, bigEndian); };
    ijEntry(v,256,3,1,bigEndian); shortVal((uint16_t)x);            // ImageWidth
    ijEntry(v,257,3,1,bigEndian); shortVal((uint16_t)y);            // ImageLength
    ijEntry(v,258,3,(uint32_t)spp,bigEndian);                       // BitsPerSample
    if(spp == 1) shortVal((uint16_t)bits); else longVal(auxOff);
    ijEntry(v,259,3,1,bigEndian); shortVal(1);                      // Compression: none
    ijEntry(v,262,3,1,bigEndian); shortVal(spp == 3 ? 2 : 1);       // Photometric
    ijEntry(v,270,2,(uint32_t)desc.size(),bigEndian); longVal(descOff);
    ijEntry(v,273,4,1,bigEndian); longVal(pixOff);                  // StripOffsets
    ijEntry(v,277,3,1,bigEndian); shortVal((uint16_t)spp);          // SamplesPerPixel
    ijEntry(v,278,3,1,bigEndian); shortVal((uint16_t)y);            // RowsPerStrip
    ijEntry(v,279,4,1,bigEndian); longVal((uint32_t)(x*y*spp*es));  // StripByteCounts
    ijEntry(v,284,3,1,bigEndian); shortVal(1);                      // PlanarConfig: chunky
    ijPut32(v, 0, bigEndian);                                       // next IFD
    if(spp > 1) for(uint64_t i = 0; i < spp; i++) ijPut16(v, (uint16_t)bits, bigEndian);
    v.insert(v.end(), desc.begin(), desc.end());
    while(v.size() < pixOff) v.push_back(0);

    const uint64_t nElems = x*y*z*spp;
    if(es == 1 || !bigEndian){
        v.insert(v.end(), data, data + nElems*es);
    } else {
        for(uint64_t i = 0; i < nElems; i++)
            for(int b = (int)es - 1; b >= 0; b--) v.push_back(data[i*es + b]);
    }
    FILE* f = openUtf8(path, "wb");
    if(!f) return false;
    const size_t w = std::fwrite(v.data(), 1, v.size(), f);
    std::fclose(f);
    return w == v.size();
}

// An ImageJ stack of 16-bit grayscale slices (little-endian), classic or BigTIFF, whose description says images=
// images and whose StripOffsets is offset (0: where the slices are, pad bytes after the description), with the z
// slices of data after it: the crafted stacks below
static bool writeImageJCrafted(const std::string& path, const uint16_t* data, uint64_t x, uint64_t y, uint64_t z,
                               bool big, const std::string& images, uint64_t offset, uint64_t pad = 0){
    std::string desc = "ImageJ=1.11a\nimages=" + images + "\nslices=" + images + "\n";
    desc.push_back('\0');
    const uint64_t n = 9, ew = big ? 20 : 12, cw = big ? 8 : 2, ow = big ? 8 : 4;
    const uint64_t ifd = big ? 16 : 8, descOff = ifd + cw + n*ew + ow, pixOff = descOff + desc.size() + pad;
    std::vector<uint8_t> v;
    auto put = [&](uint64_t val, int w){ for(int i = 0; i < w; i++) v.push_back((uint8_t)(val >> (8*i))); };
    v.push_back('I'); v.push_back('I');
    if(big){ put(43, 2); put(8, 2); put(0, 2); put(ifd, 8); }
    else   { put(42, 2); put(ifd, 4); }
    put(n, (int)cw);
    // (tag, type, count, value: SHORT values in the low bytes of the value field)
    auto entry = [&](uint16_t tag, uint16_t type, uint64_t count, uint64_t val){ put(tag, 2); put(type, 2); put(count, (int)ow); put(val, (int)ow); };
    entry(256, 3, 1, x);                                         // ImageWidth
    entry(257, 3, 1, y);                                         // ImageLength
    entry(258, 3, 1, 16);                                        // BitsPerSample
    entry(259, 3, 1, 1);                                         // Compression: none
    entry(262, 3, 1, 1);                                         // Photometric
    entry(270, 2, desc.size(), descOff);                         // ImageDescription
    entry(273, big ? 16 : 4, 1, offset ? offset : pixOff);       // StripOffsets
    entry(278, 3, 1, y);                                         // RowsPerStrip
    entry(279, big ? 16 : 4, 1, x*y*2);                          // StripByteCounts
    put(0, (int)ow);                                             // next IFD
    v.insert(v.end(), desc.begin(), desc.end());
    v.resize(pixOff, 0);
    for(uint64_t i = 0; i < x*y*z; i++) put(data[i], 2);
    FILE* f = openUtf8(path, "wb");
    if(!f) return false;
    const size_t w = std::fwrite(v.data(), 1, v.size(), f);
    std::fclose(f);
    return w == v.size();
}

// A classic TIFF of 2^31 x 2^20 pixels of 1024 planar 64-bit samples (LZW, one strip a plane of 16 bytes that are
// not data), whose bytes are 2^64: their product wraps to exactly 0
static bool writeHugeTiff(const std::string& path){
    std::vector<uint8_t> v;
    auto put = [&](uint64_t val, int w){ for(int i = 0; i < w; i++) v.push_back((uint8_t)(val >> (8*i))); };
    const uint32_t n = 10, planes = 1024, offs = 8 + 2 + n*12 + 4, cnts = offs + 4*planes, data = cnts + 4*planes;
    v.push_back('I'); v.push_back('I'); put(42, 2); put(8, 4); put(n, 2);
    auto entry = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t val){ put(tag, 2); put(type, 2); put(count, 4); put(val, 4); };
    entry(256, 4, 1, 1u << 31);          // ImageWidth
    entry(257, 4, 1, 1u << 20);          // ImageLength
    entry(258, 3, 1, 64);                // BitsPerSample
    entry(259, 3, 1, 5);                 // Compression: LZW
    entry(262, 3, 1, 1);                 // Photometric
    entry(273, 4, planes, offs);         // StripOffsets
    entry(277, 3, 1, planes);            // SamplesPerPixel
    entry(278, 4, 1, 1u << 20);          // RowsPerStrip
    entry(279, 4, planes, cnts);         // StripByteCounts
    entry(284, 3, 1, 2);                 // PlanarConfig: planar
    put(0, 4);
    for(uint32_t i = 0; i < planes; i++) put(data, 4);
    for(uint32_t i = 0; i < planes; i++) put(16, 4);
    for(int i = 0; i < 16; i++) v.push_back(0x80);
    FILE* f = openUtf8(path, "wb");
    if(!f) return false;
    const size_t w = std::fwrite(v.data(), 1, v.size(), f);
    std::fclose(f);
    return w == v.size();
}

// What f prints to stdout (the library's messages), which still goes there too; on Windows f runs and "" is
// returned, the messages not checked
static std::string printedBy(const std::string& file, const std::function<void()>& f){
#ifndef _WIN32
    std::fflush(stdout);
    const int saved = dup(1);
    FILE* out = std::fopen(file.c_str(), "w+b");
    if(saved < 0 || !out){ if(out) std::fclose(out); if(saved >= 0) close(saved); f(); return ""; }
    dup2(fileno(out), 1);
    f();
    std::fflush(stdout);
    dup2(saved, 1);
    close(saved);
    std::string text;
    std::rewind(out);
    char buf[4096];
    size_t got;
    while((got = std::fread(buf, 1, sizeof buf, out)) > 0) text.append(buf, got);
    std::fclose(out);
    std::remove(file.c_str());
    std::fwrite(text.data(), 1, text.size(), stdout);
    return text;
#else
    (void)file;
    f();
    return "";
#endif
}

// ---- Plain multi-page fixture writer -----------------------------------------
// Classic TIFF, uncompressed, one strip per page, chunky samples; little-endian
// unless bigEndian (data is in host order and swapped as written); with a
// SampleFormat tag when sampleFormat is not 0 (without one, unsigned integers).
// The library's writer picks its own strips and only writes little-endian, so
// these fixtures are written here.
static bool writePlainTiff(const std::string& path, const uint8_t* data,
                           uint64_t x, uint64_t y, uint64_t z, uint64_t spp, uint64_t bits,
                           bool bigEndian = false, uint16_t sampleFormat = 0){
    const bool be = bigEndian;
    const uint64_t es = bits/8;
    const uint64_t pageBytes = x*y*spp*(bits/8);
    const uint32_t nEntries = sampleFormat ? 11 : 10;
    const uint32_t ifdSize = 2 + nEntries*12 + 4;
    const uint32_t bpsLen = (spp > 1) ? (uint32_t)(spp*2) : 0;
    std::vector<uint8_t> v;
    v.push_back(be ? 'M' : 'I'); v.push_back(be ? 'M' : 'I'); ijPut16(v, 42, be); ijPut32(v, 8, be);
    for(uint64_t k = 0; k < z; k++){
        const uint32_t ifdOff = (uint32_t)v.size();
        const uint32_t bpsOff = ifdOff + ifdSize;
        const uint32_t pixOff = bpsOff + bpsLen;
        const uint32_t next = (k + 1 < z) ? (uint32_t)(pixOff + pageBytes) : 0;
        auto shortVal = [&](uint16_t sv){ ijPut16(v, sv, be); v.push_back(0); v.push_back(0); };
        auto longVal  = [&](uint32_t lv){ ijPut32(v, lv, be); };
        ijPut16(v, nEntries, be);
        ijEntry(v,256,3,1,be); shortVal((uint16_t)x);                  // ImageWidth
        ijEntry(v,257,3,1,be); shortVal((uint16_t)y);                  // ImageLength
        ijEntry(v,258,3,(uint32_t)spp,be);                             // BitsPerSample
        if(spp == 1) shortVal((uint16_t)bits); else longVal(bpsOff);
        ijEntry(v,259,3,1,be); shortVal(1);                            // Compression: none
        ijEntry(v,262,3,1,be); shortVal(spp == 3 ? 2 : 1);             // Photometric
        ijEntry(v,273,4,1,be); longVal(pixOff);                        // StripOffsets
        ijEntry(v,277,3,1,be); shortVal((uint16_t)spp);                // SamplesPerPixel
        ijEntry(v,278,3,1,be); shortVal((uint16_t)y);                  // RowsPerStrip
        ijEntry(v,279,4,1,be); longVal((uint32_t)pageBytes);           // StripByteCounts
        ijEntry(v,284,3,1,be); shortVal(1);                            // PlanarConfig: chunky
        if(sampleFormat){ ijEntry(v,339,3,1,be); shortVal(sampleFormat); }   // SampleFormat
        ijPut32(v, next, be);                                          // next IFD
        if(spp > 1) for(uint64_t i = 0; i < spp; i++) ijPut16(v, (uint16_t)bits, be);
        if(!be || es == 1) v.insert(v.end(), data + k*pageBytes, data + (k + 1)*pageBytes);
        else for(uint64_t i = 0; i < pageBytes; i += es)
            for(int b = (int)es - 1; b >= 0; b--) v.push_back(data[k*pageBytes + i + b]);
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if(!f) return false;
    const size_t w = std::fwrite(v.data(), 1, v.size(), f);
    std::fclose(f);
    return w == v.size();
}

// Little-endian uncompressed grayscale with several strips per page stored in
// reverse order with gaps between them, a legal layout that cannot be read as
// one contiguous block, so the readers must fall back to libtiff per strip.
static bool writeReversedStripsTiff(const std::string& path, const uint8_t* data,
                                    uint64_t x, uint64_t y, uint64_t z, uint64_t bits, uint64_t rps){
    const uint64_t es = bits/8, rowBytes = x*es, nStrips = (y + rps - 1)/rps, gap = 16;
    const uint32_t nEntries = 10;
    std::vector<uint8_t> v;
    v.push_back('I'); v.push_back('I'); ijPut16(v, 42, false); ijPut32(v, 8, false);
    for(uint64_t k = 0; k < z; k++){
        const uint32_t ifdOff = (uint32_t)v.size();
        const uint32_t offsOff = ifdOff + 2 + nEntries*12 + 4, cntsOff = offsOff + 4*(uint32_t)nStrips;
        std::vector<uint32_t> offs(nStrips), cnts(nStrips);
        uint32_t pos = cntsOff + 4*(uint32_t)nStrips;
        for(uint64_t i = nStrips; i-- > 0;){
            cnts[i] = (uint32_t)(std::min<uint64_t>(rps, y - i*rps)*rowBytes);
            offs[i] = pos; pos += cnts[i] + gap;
        }
        auto shortVal = [&](uint16_t sv){ ijPut16(v, sv, false); v.push_back(0); v.push_back(0); };
        auto longVal  = [&](uint32_t lv){ ijPut32(v, lv, false); };
        ijPut16(v, nEntries, false);
        ijEntry(v,256,3,1,false); shortVal((uint16_t)x);                  // ImageWidth
        ijEntry(v,257,3,1,false); shortVal((uint16_t)y);                  // ImageLength
        ijEntry(v,258,3,1,false); shortVal((uint16_t)bits);               // BitsPerSample
        ijEntry(v,259,3,1,false); shortVal(1);                            // Compression: none
        ijEntry(v,262,3,1,false); shortVal(1);                            // Photometric
        ijEntry(v,273,4,(uint32_t)nStrips,false); longVal(offsOff);       // StripOffsets
        ijEntry(v,277,3,1,false); shortVal(1);                            // SamplesPerPixel
        ijEntry(v,278,3,1,false); shortVal((uint16_t)rps);                // RowsPerStrip
        ijEntry(v,279,4,(uint32_t)nStrips,false); longVal(cntsOff);       // StripByteCounts
        ijEntry(v,284,3,1,false); shortVal(1);                            // PlanarConfig: chunky
        ijPut32(v, (k + 1 < z) ? pos : 0, false);                         // next IFD
        for(uint32_t o : offs) ijPut32(v, o, false);
        for(uint32_t c : cnts) ijPut32(v, c, false);
        for(uint64_t i = nStrips; i-- > 0;){
            const uint8_t* src = data + k*y*rowBytes + i*rps*rowBytes;
            v.insert(v.end(), src, src + cnts[i]);
            v.insert(v.end(), (size_t)gap, (uint8_t)0);
        }
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if(!f) return false;
    const size_t w = std::fwrite(v.data(), 1, v.size(), f);
    std::fclose(f);
    return w == v.size();
}

// ---- libtiff fixture writer ---------------------------------------------------
// Files the library's writer cannot produce, written by the libtiff built into
// it: planar color (PLANARCONFIG=2: every strip or tile of the first color,
// then of the next, one sample per pixel), any libtiff codec, any RowsPerStrip
// (rps) or tile size, big-endian, a predictor, the other bit order (fillOrder),
// another RowsPerStrip for the directories after the first (laterRps, or
// rps when 0), and an ImageDescription on the first directory (description,
// none when NULL). data is chunky (z, y, x, c) in host order.
static bool writeLibtiff(const std::string& path, const uint8_t* data, uint64_t x, uint64_t y, uint64_t z,
                         uint64_t spp, uint64_t bits, uint16_t fmt, uint16_t comp, uint32_t rps, uint32_t tile,
                         bool planar, bool bigEndian = false, uint16_t predictor = PREDICTOR_NONE,
                         uint16_t fillOrder = FILLORDER_MSB2LSB, uint32_t laterRps = 0, const char* description = nullptr){
    TIFF* tif = TIFFOpen(path.c_str(), bigEndian ? "wb" : "wl");
    if(!tif) return false;
    const uint64_t es = bits/8, planes = planar ? spp : 1, px = planar ? es : spp*es;   // px: bytes per pixel of one plane
    std::vector<uint8_t> img(x*y*px), chunk;
    bool ok = true;
    for(uint64_t k = 0; k < z && ok; k++){
        const uint32_t pageRps = (k && laterRps) ? laterRps : rps;
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)x);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)y);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)bits);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)spp);
        TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, fmt);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, spp >= 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
        if(spp == 2 || spp == 4){
            const uint16_t extra = spp == 4 ? EXTRASAMPLE_UNASSALPHA : EXTRASAMPLE_UNSPECIFIED;
            TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, (uint16_t)1, &extra);
        }
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, planar ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, comp);
        if(predictor != PREDICTOR_NONE) TIFFSetField(tif, TIFFTAG_PREDICTOR, predictor);
        if(fillOrder != FILLORDER_MSB2LSB) TIFFSetField(tif, TIFFTAG_FILLORDER, fillOrder);
        if(description && !k) TIFFSetField(tif, TIFFTAG_IMAGEDESCRIPTION, description);
        if(tile){ TIFFSetField(tif, TIFFTAG_TILEWIDTH, tile); TIFFSetField(tif, TIFFTAG_TILELENGTH, tile); }
        else TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, pageRps);
        const uint8_t* slice = data + k*x*y*spp*es;
        for(uint64_t p = 0; p < planes && ok; p++){
            if(planar) for(uint64_t i = 0; i < x*y; i++) std::memcpy(&img[i*es], slice + (i*spp + p)*es, es);
            else std::memcpy(img.data(), slice, img.size());
            // libtiff swaps big-endian data in place, so it always gets a copy.
            if(tile){
                for(uint64_t ty = 0; ty < y && ok; ty += tile)
                    for(uint64_t tx = 0; tx < x && ok; tx += tile){
                        chunk.assign((size_t)tile*tile*px, 0);
                        for(uint64_t r = 0; r < tile && ty + r < y; r++)
                            std::memcpy(&chunk[r*tile*px], &img[((ty + r)*x + tx)*px], std::min<uint64_t>(tile, x - tx)*px);
                        ok = TIFFWriteEncodedTile(tif, TIFFComputeTile(tif, (uint32_t)tx, (uint32_t)ty, 0, (uint16_t)p),
                                                  chunk.data(), (tmsize_t)chunk.size()) >= 0;
                    }
            }
            else{
                const uint64_t rows = std::min<uint64_t>(pageRps, y), strips = (y + rows - 1)/rows;
                for(uint64_t s = 0; s < strips && ok; s++){
                    const uint64_t n = std::min<uint64_t>(rows, y - s*rows)*x*px;
                    chunk.assign(img.begin() + s*rows*x*px, img.begin() + s*rows*x*px + n);
                    ok = TIFFWriteEncodedStrip(tif, (uint32_t)(p*strips + s), chunk.data(), (tmsize_t)n) == (tmsize_t)n;
                }
            }
        }
        ok = ok && TIFFWriteDirectory(tif);
    }
    TIFFClose(tif);
    return ok;
}

// ---- Deflate strips and tiles that hold more than the image takes ----------
// uint8 slices of x*y in strips of rps rows (or square tiles), each a zlib stream of one stored block (by hand:
// no compressor). A short last strip holds all rps rows, as some writers store it (its rest is 0xEE); on slice 1,
// strip or tile 1 holds twice its bytes.
static bool writeLongDeflate(const std::string& path, const uint8_t* data, uint32_t x, uint32_t y, uint32_t z, uint32_t rps, uint32_t tile){
    TIFF* tif = TIFFOpen(path.c_str(), "wl");
    if(!tif) return false;
    bool ok = true;
    for(uint32_t k = 0; k < z && ok; k++){
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, x);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, y);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)8);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
        if(tile){ TIFFSetField(tif, TIFFTAG_TILEWIDTH, tile); TIFFSetField(tif, TIFFTAG_TILELENGTH, tile); }
        else TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, rps);
        const uint32_t w = tile ? tile : x, h = tile ? tile : rps, across = (x + w - 1)/w, n = across*((y + h - 1)/h);
        for(uint32_t s = 0; s < n && ok; s++){
            std::vector<uint8_t> raw((size_t)w*h*(k == 1 && s == 1 ? 2 : 1), 0xEE);
            for(uint32_t r = 0; r < h && s/across*h + r < y; r++)
                std::memcpy(&raw[(size_t)r*w], data + ((size_t)k*y + s/across*h + r)*x + s%across*w, std::min(w, x - s%across*w));
            const uint32_t len = (uint32_t)raw.size();
            uint32_t a = 1, b = 0;
            for(uint8_t v : raw){ a = (a + v)%65521; b = (b + a)%65521; }
            std::vector<uint8_t> f = {0x78, 0x01, 0x01, (uint8_t)len, (uint8_t)(len >> 8), (uint8_t)~len, (uint8_t)(~len >> 8)};
            f.insert(f.end(), raw.begin(), raw.end());
            for(uint32_t v : {b >> 8, b, a >> 8, a}) f.push_back((uint8_t)v);
            ok = (tile ? TIFFWriteRawTile(tif, s, f.data(), (tmsize_t)f.size()) : TIFFWriteRawStrip(tif, s, f.data(), (tmsize_t)f.size())) == (tmsize_t)f.size();
        }
        ok = ok && TIFFWriteDirectory(tif);
    }
    TIFFClose(tif);
    return ok;
}

// uint16 slices of x*y, gray or planar color (spp 3, data chunky), in strips of rps rows (or square tiles) with a predictor
// (1 or 2), each a zlib stream of stored blocks made by hand. whole: a short last strip holds all rps rows. One strip or
// tile, bad of slice badSlice, ends as end says: LongSound holds 3 rows more and is sound; from MoreStops on, its values are
// wrong and its data longer than it is, by rest bytes, as a damaged stream's can be.
enum class ZipEnd { Sound, WrongSum, NoSum, LongSound, MoreStops, MoreWrongSum, MoreBadBlock };
static bool writeEndedDeflate(const std::string& path, const std::vector<uint16_t>& data, uint32_t x, uint32_t y, uint32_t z, uint32_t spp, uint32_t rps,
                              uint32_t tile, uint16_t predictor, bool whole, uint32_t badSlice, uint32_t bad, ZipEnd end, uint32_t rest){
    TIFF* tif = TIFFOpen(path.c_str(), "w8");
    if(!tif) return false;
    bool ok = true;
    for(uint32_t k = 0; k < z && ok; k++){
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, x);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, y);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)16);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)spp);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, spp == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, spp == 3 ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
        TIFFSetField(tif, TIFFTAG_PREDICTOR, predictor);
        if(tile){ TIFFSetField(tif, TIFFTAG_TILEWIDTH, tile); TIFFSetField(tif, TIFFTAG_TILELENGTH, tile); }
        else TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, rps);
        const uint32_t w = tile ? tile : x, h = tile ? tile : rps == 0xFFFFFFFFu ? y : rps, across = (x + w - 1)/w, n = across*((y + h - 1)/h);
        for(uint32_t s = 0; s < n*spp && ok; s++){
            const uint32_t plane = s/n, top = s%n/across*h, left = s%n%across*w, rows = tile || whole ? h : std::min(h, y - top);
            std::vector<uint16_t> px((size_t)w*rows, 0);
            for(uint32_t r = 0; r < rows && top + r < y; r++)
                for(uint32_t c = 0; c < w && left + c < x; c++) px[(size_t)r*w + c] = data[(((size_t)k*y + top + r)*x + left + c)*spp + plane];
            const ZipEnd e = k == badSlice && s == bad ? end : ZipEnd::Sound;
            const bool more = e >= ZipEnd::MoreStops;
            if(more) for(uint16_t& v : px) v = (uint16_t)(v ^ 0x0101);
            if(predictor == PREDICTOR_HORIZONTAL)
                for(uint32_t r = 0; r < rows; r++) for(uint32_t c = w - 1; c > 0; c--) px[(size_t)r*w + c] = (uint16_t)(px[(size_t)r*w + c] - px[(size_t)r*w + c - 1]);
            std::vector<uint8_t> f = {0x78, 0x01};
            uint32_t a = 1, b = 0;
            const auto block = [&](const uint8_t* p, uint32_t len, bool last){
                for(uint32_t v : {last ? 1u : 0u, len, len >> 8, ~len, ~len >> 8}) f.push_back((uint8_t)v);
                f.insert(f.end(), p, p + len);
                for(uint32_t i = 0; i < len; i++){ a = (a + p[i])%65521; b = (b + a)%65521; }
            };
            block((const uint8_t*)px.data(), (uint32_t)(px.size()*2), !more && e != ZipEnd::LongSound);
            if(more || e == ZipEnd::LongSound){
                const std::vector<uint8_t> after(more ? rest : (size_t)3*w*2, 0x5A);
                block(after.data(), (uint32_t)after.size(), e == ZipEnd::MoreWrongSum || e == ZipEnd::LongSound);
            }
            if(e == ZipEnd::MoreBadBlock) f.insert(f.end(), {0x07, 0, 0, 0, 0, 0, 0, 0});   // (a block of the kind that does not exist)
            else if(e != ZipEnd::NoSum && e != ZipEnd::MoreStops){
                if(e == ZipEnd::WrongSum || e == ZipEnd::MoreWrongSum) a ^= 1;
                for(uint32_t v : {b >> 8, b, a >> 8, a}) f.push_back((uint8_t)v);
            }
            ok = (tile ? TIFFWriteRawTile(tif, s, f.data(), (tmsize_t)f.size()) : TIFFWriteRawStrip(tif, s, f.data(), (tmsize_t)f.size())) == (tmsize_t)f.size();
        }
        ok = ok && TIFFWriteDirectory(tif);
    }
    TIFFClose(tif);
    return ok;
}

// The same file by libtiff's scanlines, every plane of every slice in order: 1 the values, 0 others, -1 an error
static int scanlinesAs(const std::string& path, const std::vector<uint16_t>& data, uint32_t x, uint32_t y, uint32_t z, uint32_t spp){
    TIFF* tif = TIFFOpen(path.c_str(), "r");
    if(!tif) return -1;
    int result = 1;
    std::vector<uint16_t> line(x);
    for(uint32_t k = 0; k < z && result >= 0; k++){
        if(k && !TIFFReadDirectory(tif)) result = -1;
        for(uint32_t p = 0; p < spp; p++) for(uint32_t r = 0; r < y && result >= 0; r++){
            if(TIFFReadScanline(tif, line.data(), r, (uint16_t)p) < 0){ result = -1; break; }
            for(uint32_t c = 0; c < x; c++) if(line[c] != data[(((size_t)k*y + r)*x + c)*spp + p]) result = 0;
        }
    }
    TIFFClose(tif);
    return result;
}

// ---- Stacks of directories unlike each other ------------------------------
// One directory a slice, each as its MixedDir says (size, pixels, rows per
// strip or tile size, codec, planar), its data chunky (y, x, c) in host order.
struct MixedDir { uint32_t x, y, bits, spp, rps, tile; uint16_t comp; bool planar; uint16_t format = 0; };   // (format: 0 for no tag)
static bool writeMixedTiff(const std::string& path, const std::vector<MixedDir>& dirs, const std::vector<std::vector<uint8_t>>& data){
    TIFF* tif = TIFFOpen(path.c_str(), "w8");
    if(!tif) return false;
    bool ok = true;
    for(size_t k = 0; k < dirs.size() && ok; k++){
        const MixedDir& d = dirs[k];
        const uint64_t es = d.bits/8, planes = d.planar ? d.spp : 1, px = d.planar ? es : d.spp*es;
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, d.x);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, d.y);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)d.bits);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)d.spp);
        if(d.format) TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, d.format);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, d.spp >= 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, d.planar ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, d.comp);
        if(d.tile){ TIFFSetField(tif, TIFFTAG_TILEWIDTH, d.tile); TIFFSetField(tif, TIFFTAG_TILELENGTH, d.tile); }
        else TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, d.rps);
        std::vector<uint8_t> img((uint64_t)d.x*d.y*px), chunk;
        for(uint64_t p = 0; p < planes && ok; p++){
            if(d.planar) for(uint64_t i = 0; i < (uint64_t)d.x*d.y; i++) std::memcpy(&img[i*es], &data[k][(i*d.spp + p)*es], es);
            else img = data[k];
            if(d.tile){
                for(uint32_t ty = 0; ty < d.y && ok; ty += d.tile)
                    for(uint32_t tx = 0; tx < d.x && ok; tx += d.tile){
                        chunk.assign((uint64_t)d.tile*d.tile*px, 0);
                        for(uint32_t r = 0; r < d.tile && ty + r < d.y; r++)
                            std::memcpy(&chunk[(uint64_t)r*d.tile*px], &img[((uint64_t)(ty + r)*d.x + tx)*px], std::min(d.tile, d.x - tx)*px);
                        ok = TIFFWriteEncodedTile(tif, TIFFComputeTile(tif, tx, ty, 0, (uint16_t)p), chunk.data(), (tmsize_t)chunk.size()) >= 0;
                    }
            }
            else{
                const uint32_t rows = std::min(d.rps, d.y), strips = (d.y + rows - 1)/rows;
                for(uint32_t st = 0; st < strips && ok; st++){
                    const uint64_t n = (uint64_t)std::min(rows, d.y - st*rows)*d.x*px;
                    ok = TIFFWriteEncodedStrip(tif, (uint32_t)(p*strips + st), &img[(uint64_t)st*rows*d.x*px], (tmsize_t)n) == (tmsize_t)n;
                }
            }
        }
        ok = ok && TIFFWriteDirectory(tif);
    }
    TIFFClose(tif);
    return ok;
}

#ifdef __linux__
// Copies the directories of a file of writeMixedTiff's (BigTIFF, little-endian) to places that depend on nothing but their
// number, past its data, and has the file name those: two files' directories then lie at the same offsets
static bool moveDirectories(const std::string& path){
    const uint64_t first = (uint64_t)1 << 18, apart = 1024;
    FILE* f = std::fopen(path.c_str(), "r+b");
    if(!f) return false;
    bool ok = !std::fseek(f, 0, SEEK_END) && (uint64_t)std::ftell(f) <= first;
    uint64_t link = 8, at = 0;   // (where the offset of the next directory stands)
    ok = ok && !std::fseek(f, (long)link, SEEK_SET) && std::fread(&at, 8, 1, f) == 1;
    for(uint64_t k = 0; ok && at; k++){
        uint64_t entries = 0;
        ok = !std::fseek(f, (long)at, SEEK_SET) && std::fread(&entries, 8, 1, f) == 1 && 16 + 20*entries <= apart;
        std::vector<uint8_t> ifd(ok ? 16 + 20*entries : 0);
        ok = ok && !std::fseek(f, (long)at, SEEK_SET) && std::fread(ifd.data(), 1, ifd.size(), f) == ifd.size();
        const uint64_t to = first + k*apart;
        ok = ok && !std::fseek(f, (long)link, SEEK_SET) && std::fwrite(&to, 8, 1, f) == 1;
        ok = ok && !std::fseek(f, (long)to, SEEK_SET) && std::fwrite(ifd.data(), 1, ifd.size(), f) == ifd.size();
        if(ok) std::memcpy(&at, &ifd[ifd.size() - 8], 8);
        link = to + ifd.size() - 8;
    }
    return std::fclose(f) == 0 && ok;
}
#endif

// Offset and byte count of one strip, for damaging it on purpose. Handles the
// little-endian classic and BigTIFF files this test writes.
static bool stripLocation(const std::string& path, uint64_t page, uint64_t strip,
                          uint64_t* off, uint64_t* cnt){
    FILE* f = std::fopen(path.c_str(), "rb");
    if(!f) return false;
    auto rd = [&](uint64_t pos, uint8_t* dst, size_t n){
        return std::fseek(f, (long)pos, SEEK_SET) == 0 && std::fread(dst, 1, n, f) == n; };
    auto le = [](const uint8_t* b, int n){ uint64_t val = 0; for(int i = n - 1; i >= 0; i--) val = (val << 8) | b[i]; return val; };
    uint8_t h[16];
    bool ok = rd(0, h, 16) && h[0] == 'I' && h[1] == 'I';
    const bool big = ok && h[2] == 43;
    const int cntSz = big ? 8 : 2, entSz = big ? 20 : 12, offSz = big ? 8 : 4;
    uint64_t ifd = big ? le(h + 8, 8) : le(h + 4, 4);
    uint8_t b[20];
    for(uint64_t pg = 0; ok && pg < page; pg++){
        ok = rd(ifd, b, cntSz) && rd(ifd + cntSz + le(b, cntSz)*entSz, b, offSz);
        ifd = le(b, offSz);
    }
    const uint64_t n = (ok && rd(ifd, b, cntSz)) ? le(b, cntSz) : 0;
    bool haveOff = false, haveCnt = false;
    for(uint64_t e = 0; ok && e < n; e++){
        ok = rd(ifd + cntSz + e*entSz, b, entSz);
        const uint64_t tag = le(b, 2), typ = le(b + 2, 2), count = big ? le(b + 4, 8) : le(b + 4, 4);
        if(!ok || (tag != 273 && tag != 279)) continue;
        const int sz = typ == 16 ? 8 : typ == 4 ? 4 : typ == 3 ? 2 : 0;
        if(!sz || strip >= count){ ok = false; break; }
        const uint8_t* field = b + (big ? 12 : 8);
        uint8_t val[8];
        if(count*sz <= (uint64_t)offSz) std::memcpy(val, field + strip*sz, sz);
        else ok = rd(le(field, offSz) + strip*sz, val, sz);
        if(tag == 273){ *off = le(val, sz); haveOff = true; } else { *cnt = le(val, sz); haveCnt = true; }
    }
    std::fclose(f);
    return ok && haveOff && haveCnt;
}

// Drop the last `cut` bytes of a file, as an interrupted copy would.
static bool truncateFile(const std::string& path, uint64_t cut){
    FILE* f = std::fopen(path.c_str(), "rb");
    if(!f) return false;
    std::vector<uint8_t> v;
    uint8_t buf[65536];
    size_t n;
    while((n = std::fread(buf, 1, sizeof buf, f)) > 0) v.insert(v.end(), buf, buf + n);
    std::fclose(f);
    if(cut >= v.size()) return false;
    f = std::fopen(path.c_str(), "wb");
    if(!f) return false;
    const size_t keep = v.size() - cut;
    const size_t w = std::fwrite(v.data(), 1, keep, f);
    std::fclose(f);
    return w == keep;
}

static std::vector<uint8_t> readFileBytes(const std::string& path){
    std::vector<uint8_t> v;
    FILE* f = std::fopen(path.c_str(), "rb");
    if(!f) return v;
    uint8_t buf[65536];
    size_t n;
    while((n = std::fread(buf, 1, sizeof buf, f)) > 0) v.insert(v.end(), buf, buf + n);
    std::fclose(f);
    return v;
}

// The first value of a SHORT, LONG or LONG8 tag in a file's first directory,
// read from the bytes so it checks what is on disk rather than what libtiff
// makes of it. False if the tag is absent. Little-endian TIFF or BigTIFF.
static bool firstTag(const std::vector<uint8_t>& f, uint64_t tag, uint64_t* value){
    auto u = [&](uint64_t off, int n){
        uint64_t v = 0;
        for(int i = n - 1; i >= 0; i--) v = (v << 8) | f[off + i];
        return v;
    };
    if(f.size() < 16 || f[0] != 'I' || f[1] != 'I') return false;
    const bool big = u(2, 2) == 43;
    const uint64_t ifd = big ? u(8, 8) : u(4, 4);
    if(ifd + 8 > f.size()) return false;
    const uint64_t n = big ? u(ifd, 8) : u(ifd, 2), size = big ? 20 : 12, first = ifd + (big ? 8 : 2);
    for(uint64_t e = 0; e < n && first + (e + 1)*size <= f.size(); e++){
        const uint64_t p = first + e*size;
        if(u(p, 2) != tag) continue;
        const uint64_t type = u(p + 2, 2), count = big ? u(p + 4, 8) : u(p + 4, 4), val = p + (big ? 12 : 8);
        const int width = type == 3 ? 2 : type == 4 ? 4 : type == 16 ? 8 : 0;
        if(!width || !count) return false;
        // Values that do not fit in the entry are stored elsewhere, at the offset it holds.
        const uint64_t at = count*width <= (big ? 8u : 4u) ? val : (big ? u(val, 8) : u(val, 4));
        if(at + width > f.size()) return false;
        *value = u(at, width);
        return true;
    }
    return false;
}

// RowsPerStrip of a file's first directory (0 if absent).
static uint64_t firstRowsPerStrip(const std::vector<uint8_t>& f){
    uint64_t v = 0;
    return firstTag(f, 278, &v) ? v : 0;
}

// Column-major MATLAB layout (y, x[, c], z) of a chunky row-major source.
static std::vector<uint8_t> flipped(const uint8_t* src, uint64_t x, uint64_t y, uint64_t z,
                                    uint64_t spp, uint64_t es){
    std::vector<uint8_t> out(x*y*z*spp*es);
    for(uint64_t k = 0; k < z; k++)
        for(uint64_t i = 0; i < y; i++)
            for(uint64_t j = 0; j < x; j++)
                for(uint64_t c = 0; c < spp; c++)
                    std::memcpy(&out[(i + j*y + c*x*y + k*x*y*spp)*es],
                                src + (((k*y + i)*x + j)*spp + c)*es, es);
    return out;
}

// The scanline fallbacks are internal: the readers only use them when a strip
// fails to decode, so valid files never reach them. Call them directly.
uint8_t readTiffParallelBak(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint8_t flipXY);
uint8_t readTiffParallel2DBak(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint8_t flipXY);

// Run one fallback read into a poisoned, guarded buffer: unwritten bytes keep
// the poison and any write past the end changes the guard.
static bool fallbackMatches(bool twoD, const std::string& path, uint64_t x, uint64_t y, uint64_t z,
                            uint64_t spp, uint64_t bits, uint64_t startSlice, bool flip,
                            const std::vector<uint8_t>& expected){
    const size_t guard = 4096;
    std::vector<uint8_t> out(expected.size() + guard, 0xA5);
    const uint8_t err = twoD ? readTiffParallel2DBak(x, y, z, path.c_str(), out.data(), bits, startSlice, flip)
                             : readTiffParallelBak(x, y, z, path.c_str(), out.data(), bits, startSlice, flip);
    bool guardOK = true;
    for(size_t i = expected.size(); i < out.size(); i++) guardOK = guardOK && out[i] == 0xA5;
    (void)spp;
    return !err && guardOK && std::memcmp(out.data(), expected.data(), expected.size()) == 0;
}

// Whether uncompressed strips whose byte counts in the file are wrong read right. The reader opens files without libtiff's
// memory map on Linux, where libtiff then reads as many bytes as the rows need. From a map, on macOS and Windows, it goes by the
// byte count: such a file is an error there, but for one strip an image, whose count libtiff corrects, and never wrong values
#ifdef __linux__
static const bool wrongCountsRead = true;
#else
static const bool wrongCountsRead = false;
#endif

// Reads slices [z0, z1) (z0 -1: all) of path into a poisoned buffer: 1 as expected (the whole stack, (z, y, x, c)), 0 other
// values, -1 an error
static int readsAs(const std::string& path, const std::vector<uint8_t>& whole, uint64_t x, uint64_t y, uint64_t z, uint64_t spp,
                   uint64_t es, int64_t z0, int64_t z1, bool flip, int threads){
    const uint64_t slice = x*y*spp*es, first = z0 < 0 ? 0 : (uint64_t)z0, n = z0 < 0 ? z : (uint64_t)(z1 - z0);
    std::vector<uint8_t> want(whole.begin() + first*slice, whole.begin() + (first + n)*slice), out(n*slice, 0xA5);
    if(flip) want = flipped(want.data(), x, y, n, spp, es);
    std::vector<uint64_t> range;
    if(z0 >= 0) range = {(uint64_t)z0, (uint64_t)z1};
    TiffInfo info;
    const int before = omp_get_max_threads();
    omp_set_num_threads(threads);
    const bool ok = !getTiffInfo(path.c_str(), info) && info.z == z && readTiffParallelInfo(path.c_str(), info, out.data(), flip, range);
    omp_set_num_threads(before);
    return !ok ? -1 : out == want;
}

#ifndef _WIN32
// ---- Writes cut short (see main): a stack whose slice k is cutSlice(k), a
// check that a file holds only whole slices of it, and the test run as a
// child that writes it (--write-child), to be killed
static const char* selfPath = "";
static std::vector<uint16_t> cutSlice(uint64_t x, uint64_t y, uint64_t k){
    std::vector<uint16_t> d(x*y);
    for(uint64_t r = 0; r < y; r++)
        for(uint64_t c = 0; c < x; c++) d[r*x + c] = (uint16_t)((k*1009 + r*31 + c*7 + ((r*c) % 13) + 13) & 0xFFFF);
    return d;
}
static std::vector<uint16_t> cutStack(uint64_t x, uint64_t y, uint64_t z){
    std::vector<uint16_t> d(x*y*z);
    for(uint64_t k = 0; k < z; k++){ const std::vector<uint16_t> s = cutSlice(x, y, k); std::memcpy(&d[k*x*y], s.data(), s.size()*2); }
    return d;
}
// Whether file f holds only whole slices of cutStack's stack: libtiff walks
// directories whose every strip is in the file, getTiffInfo finds as many
// slices, and each reads back as written (found: how many; no file, or a file
// with no directory yet, holds 0). mayBreakOff: the list of directories may break
// off after them (getTiffInfo's 2), as the classic layout's does in a write cut
// short, whose last directory already links to one that was not written
static bool onlyWholeSlices(const std::string& f, uint64_t x, uint64_t y, uint64_t maxZ, uint64_t& found, std::string& why, bool mayBreakOff = false){
    found = 0;
    FILE* fp = std::fopen(f.c_str(), "rb");
    if(!fp) return true;
    std::fseek(fp, 0, SEEK_END);
    const uint64_t size = (uint64_t)std::ftell(fp);
    std::fclose(fp);
    const TIFFErrorHandler eh = TIFFSetErrorHandler(NULL), wh = TIFFSetWarningHandler(NULL);
    uint64_t dirs = 0;
    bool inFile = true;
    TIFF* t = TIFFOpen(f.c_str(), "r");
    if(t){
        do{
            for(uint32_t k = 0; k < TIFFNumberOfStrips(t) && inFile; k++){
                const uint64_t o = TIFFGetStrileOffset(t, k), n = TIFFGetStrileByteCount(t, k);
                inFile = n && o + n <= size;
            }
            if(!inFile) break;
            dirs++;
        } while(TIFFReadDirectory(t));
        TIFFClose(t);
    }
    TIFFSetErrorHandler(eh);
    TIFFSetWarningHandler(wh);
    if(!inFile){ why = "directory " + std::to_string(dirs) + " has a strip that is not in the file"; return false; }
    if(!dirs) return true;
    TiffInfo info;
    const uint8_t bad = getTiffInfo(f.c_str(), info);
    if(bad && !(bad == 2 && mayBreakOff)){ why = "getTiffInfo returned " + std::to_string((int)bad) + ", where libtiff walks " + std::to_string(dirs) + " directories"; return false; }
    if(info.z != dirs || info.z > maxZ || info.x != x || info.y != y){
        why = "getTiffInfo finds " + std::to_string(info.z) + " slices, libtiff " + std::to_string(dirs);
        return false;
    }
    std::vector<uint16_t> got(x*y);
    for(uint64_t k = 0; k < info.z; k++)
        if(!readTiffParallelInfo(f.c_str(), info, got.data(), 0, {k}) || got != cutSlice(x, y, k)){
            why = "slice " + std::to_string(k) + " does not read back as written";
            return false;
        }
    found = info.z;
    return true;
}
// Runs this test as a child writing cutStack's stack to f in mode, killed
// (SIGKILL) after killAfter seconds unless that is negative; returns the
// seconds it ran (negative if it could not run, or ended by itself and failed)
static double runChild(const char* self, const std::string& f, const char* mode, uint64_t x, uint64_t y, uint64_t z, double killAfter){
    const std::string sx = std::to_string(x), sy = std::to_string(y), sz = std::to_string(z);
    const char* args[] = {self, "--write-child", f.c_str(), mode, sx.c_str(), sy.c_str(), sz.c_str(), NULL};
    pid_t pid = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if(posix_spawn(&pid, self, NULL, NULL, (char* const*)args, environ) != 0) return -1;
    if(killAfter >= 0){
        std::this_thread::sleep_for(std::chrono::duration<double>(killAfter));
        kill(pid, SIGKILL);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // (one to be killed can have ended just before, but not have failed or crashed)
    if(!(WIFEXITED(status) && WEXITSTATUS(status) == 0) && !(killAfter >= 0 && WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL)) return -1;
    return t;
}
#endif

// A stack of 4 images of 4 x 4 behind the header, then their directories, each of 9 tags and more others; the last link is the file's end
static std::vector<uint8_t> stackByHand(const bool big, const bool swapped, const uint32_t more){
    const int count = big ? 8 : 2, field = big ? 8 : 4, tags = 9 + (int)more;
    const uint64_t apart = (uint64_t)count + (uint64_t)tags*(4 + 2*field) + field, first = 16 + 4*32;
    std::vector<uint8_t> b(first + 4*apart, 7);
    const auto put = [&](uint64_t at, uint64_t v, int n){ for(int i = 0; i < n; i++) b[at + (swapped ? n - 1 - i : i)] = (uint8_t)(i < 8 ? v >> 8*i : 0); };
    b[0] = b[1] = swapped ? 'M' : 'I';
    put(2, big ? 43 : 42, 2);
    if(big){ put(4, 8, 2); put(6, 0, 2); }
    put(big ? 8 : 4, first, field);
    for(uint64_t z = 0; z < 4; z++){
        const uint64_t d = first + z*apart, tag[9][3] = {{256, 4, 4}, {257, 4, 4}, {258, 3, 16}, {259, 3, 1}, {262, 3, 1}, {273, 4, 16 + z*32}, {277, 3, 1}, {278, 4, 4}, {279, 4, 32}};
        put(d, (uint64_t)tags, count);
        for(int i = 0; i < tags; i++){
            const uint64_t e = d + count + (uint64_t)i*(4 + 2*field);
            put(e, i < 9 ? tag[i][0] : 60000 + i, 2);
            put(e + 2, i < 9 ? tag[i][1] : 3, 2);
            put(e + 4, 1, field);
            put(e + 4 + field, 0, field);
            if(i < 9 && tag[i][1] == 4) put(e + 4 + field, tag[i][2], 4); else put(e + 4 + field, i < 9 ? tag[i][2] : 1, 2);
        }
        put(d + apart - field, z < 3 ? d + apart : 0, field);
    }
    return b;
}

int main(int argc, char** argv){
#ifndef _WIN32
    // (the writer of a test of writes cut short: roundtripTest --write-child <file> <mode> <x> <y> <z>)
    if(argc >= 7 && !std::strcmp(argv[1], "--write-child")){
        const uint64_t cx = std::strtoull(argv[4], 0, 10), cy = std::strtoull(argv[5], 0, 10), cz = std::strtoull(argv[6], 0, 10);
        const std::vector<uint16_t> d = cutStack(cx, cy, cz);
        return writeTiffParallelWrapper(cx, cy, cz, argv[2], d.data(), 16, 0, 0, argv[3], false, "lzw", 1, 0) ? 1 : 0;
    }
    selfPath = argv[0];
#endif
    const std::string dir = (argc > 1) ? argv[1] : ".";

    const uint64_t x = 40, y = 24, z = 3;
    const uint64_t stripSize = 8;
    const uint64_t n = x * y * z;

    const Case cases[] = {
        {"uint8",  8,  1}, {"uint16", 16, 1}, {"int16",  16, 2},
        {"int32",  32, 2}, {"float",  32, 3}, {"double", 64, 3},
    };
    const char* comps[] = {"none", "lzw", "zstd"};
    // 0 = striped. 16 gives a 3x2 grid over the 40x24 image, ragged in both
    // directions, so the padded edge tiles are exercised too.
    const uint64_t tiles[] = {0, 16};

    std::mt19937 rng(1234567u);
    std::uniform_int_distribution<int> byteDist(0, 255);

    int total = 0, failures = 0;
    for (const Case& c : cases){
        const uint64_t es = c.bits / 8;
        const uint64_t nbytes = n * es;

        std::vector<uint8_t> orig(nbytes);
        for (uint64_t i = 0; i < nbytes; i++) orig[i] = static_cast<uint8_t>(byteDist(rng));

        for (const char* comp : comps)
        for (const uint64_t tile : tiles){
            total++;
            char lbl[24];
            std::snprintf(lbl, sizeof lbl, "%s/%s", comp, tile ? "tile" : "strip");
            const std::string path = dir + "/rt_" + c.name + "_" + comp + "_t" + std::to_string(tile) + ".tif";

            step(c.name, lbl, "write");
            uint8_t werr = writeTiffParallelWrapper(x, y, z, path.c_str(), orig.data(), c.bits,
                                                    0, stripSize, "w", false,
                                                    std::string(comp), c.sampleFormat, tile);
            if (werr){ std::printf("FAIL  %-6s %-10s  (write error)\n", c.name, lbl); failures++; continue; }

            // Metadata should round trip.
            step(c.name, lbl, "read metadata");
            const uint64_t rbits = getDataType(path.c_str());
            const uint64_t rfmt  = getSampleFormat(path.c_str());
            uint64_t* dims = getImageSize(path.c_str());   // {y, x, z}
            const bool metaOK = rbits == c.bits && rfmt == c.sampleFormat &&
                                dims[0] == y && dims[1] == x && dims[2] == z;
            step(c.name, lbl, "free metadata buffer");
            free(dims);

            // No-flip read (the Python/C layout) must be byte-identical to what we wrote.
            step(c.name, lbl, "read no-flip");
            void* rbuf = readTiffParallelWrapperNoXYFlip(path.c_str(), {});
            const bool dataOK = rbuf && std::memcmp(rbuf, orig.data(), nbytes) == 0;
            step(c.name, lbl, "free no-flip buffer");
            free(rbuf);

            // Flip read (the MATLAB (y,x,z) column-major layout): compare against the
            // transpose of the original, exercising the flipTransposeStrip path.
            step(c.name, lbl, "read flip");
            std::vector<uint8_t> expFlip(nbytes);
            for (uint64_t zi = 0; zi < z; zi++)
                for (uint64_t yi = 0; yi < y; yi++)
                    for (uint64_t xi = 0; xi < x; xi++)
                        std::memcpy(&expFlip[(yi + xi*y + zi*x*y) * es],
                                    &orig[(zi*y*x + yi*x + xi) * es], es);
            void* fbuf = readTiffParallelWrapper(path.c_str());
            const bool flipOK = fbuf && std::memcmp(fbuf, expFlip.data(), nbytes) == 0;
            step(c.name, lbl, "free flip buffer");
            free(fbuf);

            std::remove(path.c_str());

            if (metaOK && dataOK && flipOK){
                std::printf("PASS  %-6s %-10s\n", c.name, lbl);
            } else {
                std::printf("FAIL  %-6s %-10s  (meta=%d noflip=%d flip=%d)\n",
                            c.name, lbl, (int)metaOK, (int)dataOK, (int)flipOK);
                failures++;
            }
        }
    }

    // ---- ImageJ-format files: RGB sample scaling, z-range offset, byte order.
    {
        const uint64_t ix = 40, iy = 24, iz = 3;

        // Chunky RGB uint8 with distinct per-channel patterns.
        std::vector<uint8_t> rgb(ix*iy*iz*3);
        for(uint64_t k = 0; k < iz; k++)
            for(uint64_t i = 0; i < iy; i++)
                for(uint64_t j = 0; j < ix; j++){
                    uint8_t* p = &rgb[((k*iy + i)*ix + j)*3];
                    p[0] = (uint8_t)((j*3 + k*7) % 250);
                    p[1] = (uint8_t)((i*5 + k*11) % 250);
                    p[2] = (uint8_t)((j + i*2 + k*13) % 250);
                }
        std::vector<uint16_t> g16(ix*iy*iz);
        for(uint64_t i = 0; i < g16.size(); i++) g16[i] = (uint16_t)((i*7 + 13) % 6000);

        struct IJCase { const char* name; const uint8_t* data; uint64_t spp, bits; bool be; };
        const IJCase ijCases[] = {
            {"ij-rgb",    rgb.data(),                 3, 8,  false},
            {"ij-g16-le", (const uint8_t*)g16.data(), 1, 16, false},
            {"ij-g16-be", (const uint8_t*)g16.data(), 1, 16, true},
        };
        for(const IJCase& c : ijCases){
            total++;
            const std::string path = dir + "/" + c.name + ".tif";
            const uint64_t es = c.bits/8;
            const uint64_t sliceBytes = ix*iy*c.spp*es;

            step(c.name, "imagej", "write fixture");
            if(!writeImageJTiff(path, c.data, ix, iy, iz, c.spp, c.bits, c.be)){
                std::printf("FAIL  %-9s (fixture write)\n", c.name); failures++; continue;
            }

            // No-flip read must reproduce the host-order source exactly.
            step(c.name, "imagej", "read no-flip");
            void* nf = readTiffParallelWrapperNoXYFlip(path.c_str(), {});
            const bool nfOK = nf && std::memcmp(nf, c.data, iz*sliceBytes) == 0;
            free(nf);

            // z-range [1,3) must start at slice 1, not slice 0.
            step(c.name, "imagej", "read z-range");
            void* zr = readTiffParallelWrapperNoXYFlip(path.c_str(), {1, 3});
            const bool zrOK = zr && std::memcmp(zr, c.data + sliceBytes, 2*sliceBytes) == 0;
            free(zr);

            // Flip read: column-major (y, x[, c], z), the layout the mex returns.
            step(c.name, "imagej", "read flip");
            std::vector<uint8_t> expFlip(iz*sliceBytes);
            for(uint64_t k = 0; k < iz; k++)
                for(uint64_t i = 0; i < iy; i++)
                    for(uint64_t j = 0; j < ix; j++)
                        for(uint64_t ch = 0; ch < c.spp; ch++)
                            std::memcpy(&expFlip[(i + j*iy + ch*ix*iy + k*ix*iy*c.spp)*es],
                                        c.data + (((k*iy + i)*ix + j)*c.spp + ch)*es, es);
            void* fl = readTiffParallelWrapper(path.c_str());
            const bool flOK = fl && std::memcmp(fl, expFlip.data(), expFlip.size()) == 0;
            free(fl);

            std::remove(path.c_str());
            if(nfOK && zrOK && flOK){
                std::printf("PASS  %-9s imagej\n", c.name);
            } else {
                std::printf("FAIL  %-9s imagej  (noflip=%d zrange=%d flip=%d)\n",
                            c.name, (int)nfOK, (int)zrOK, (int)flOK);
                failures++;
            }
        }
    }

    // ---- ImageJ stacks read by several threads, each its own run of 4 MB
    // blocks of whole rows: slices of more than one block (a run then starts
    // and ends inside a slice), runs of whole slices, a single slice, every
    // sample size in both byte orders, RGB and odd sizes; each read whole and
    // as a slice range, in both layouts, with 1, 3 and every thread.
    {
        struct IJP { const char* name; uint64_t x, y, z, spp, bits; bool be; };
        const IJP ijpCases[] = {
            {"ijp-g16-be-cut", 1500, 1500,  7, 1, 16, true},    // 4.5 MB slices, two blocks each
            {"ijp-rgb8-cut",   1500, 1000,  3, 3,  8, false},   // the same in RGB
            {"ijp-g64-be-one",  900,  800,  1, 1, 64, true},    // one 5.8 MB slice, two blocks
            {"ijp-g8-odd",       37,   29, 11, 1,  8, false},
            {"ijp-g32-be",       40,   24,  9, 1, 32, true},
            {"ijp-g64-be",       33,   21,  9, 1, 64, true},
            {"ijp-g64-le",       33,   21,  9, 1, 64, false},
            {"ijp-rgb16-be",     40,   24,  9, 3, 16, true},
        };
        const int prevThreads = omp_get_max_threads();
        for(const IJP& c : ijpCases){
            total++;
            const uint64_t es = c.bits/8, sliceBytes = c.x*c.y*c.spp*es;
            std::vector<uint8_t> src(sliceBytes*c.z);
            uint64_t st = 0x9E3779B97F4A7C15ull ^ (c.x*131 + c.y*7 + c.bits);
            for(uint8_t& b : src){ st = st*6364136223846793005ull + 1442695040888963407ull; b = (uint8_t)(st >> 56); }
            // The flip layout: column-major (y, x[, c], z)
            std::vector<uint8_t> flipped(src.size());
            for(uint64_t k = 0; k < c.z; k++)
                for(uint64_t i = 0; i < c.y; i++)
                    for(uint64_t j = 0; j < c.x; j++)
                        for(uint64_t ch = 0; ch < c.spp; ch++)
                            std::memcpy(&flipped[(i + j*c.y + ch*c.x*c.y + k*c.x*c.y*c.spp)*es],
                                        &src[(((k*c.y + i)*c.x + j)*c.spp + ch)*es], es);
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "imagej-par", "write fixture");
            const bool made = writeImageJTiff(path, src.data(), c.x, c.y, c.z, c.spp, c.bits, c.be);
            // A slice range inside the stack (the whole of a single slice)
            const uint64_t a = c.z > 2 ? 1 : 0, e = c.z > 2 ? c.z - 1 : c.z;
            std::string bad = made ? "" : " fixture";
            for(int t : {1, 3, prevThreads}){
                omp_set_num_threads(t);
                step(c.name, "imagej-par", "reads");
                void* nf = made ? readTiffParallelWrapperNoXYFlip(path.c_str(), {}) : nullptr;
                void* nr = made ? readTiffParallelWrapperNoXYFlip(path.c_str(), {a, e}) : nullptr;
                void* fl = made ? readTiffParallelWrapper(path.c_str()) : nullptr;
                void* fr = made ? readTiffParallelWrapper(path.c_str(), {a, e}) : nullptr;
                const bool good = nf && std::memcmp(nf, src.data(), src.size()) == 0
                    && nr && std::memcmp(nr, src.data() + a*sliceBytes, (e - a)*sliceBytes) == 0
                    && fl && std::memcmp(fl, flipped.data(), flipped.size()) == 0
                    && fr && std::memcmp(fr, flipped.data() + a*sliceBytes, (e - a)*sliceBytes) == 0;
                free(nf); free(nr); free(fl); free(fr);
                if(made && !good) bad += " " + std::to_string(t) + " threads";
            }
            omp_set_num_threads(prevThreads);
            std::remove(path.c_str());
            if(bad.empty()) std::printf("PASS  %-14s imagej-par\n", c.name);
            else { std::printf("FAIL  %-14s imagej-par (%s)\n", c.name, bad.c_str() + 1); failures++; }
        }
    }

    // ---- Scanline fallbacks, called directly on valid files. Wide and tall
    // images (the old row offset only ran past the buffer when x < y), 3D, 2D
    // and an offset z-range, both layouts, grayscale from the library's writer
    // and hand-written RGB.
    {
        struct FB { const char* name; uint64_t x, y, spp, bits; uint16_t fmt; const char* comp; };
        const FB fbs[] = {
            {"u16-lzw-wide",  40, 24, 1, 16, 1, "lzw"},
            {"u16-lzw-tall",  24, 40, 1, 16, 1, "lzw"},
            {"u8-none-tall",  24, 40, 1,  8, 1, "none"},
            {"f32-zstd-wide", 40, 24, 1, 32, 3, "zstd"},
            {"rgb8-wide",     40, 24, 3,  8, 1, nullptr},
            {"rgb8-tall",     24, 40, 3,  8, 1, nullptr},
        };
        std::mt19937 frng(7654321u);
        std::uniform_int_distribution<int> fbyte(0, 255);
        for(const FB& c : fbs){
            const uint64_t fz = 3, es = c.bits/8, slice = c.x*c.y*c.spp*es;
            std::vector<uint8_t> src(slice*fz);
            for(auto& v8 : src) v8 = (uint8_t)fbyte(frng);
            if(c.bits == 32) for(uint64_t i = 0; i < src.size(); i += 4) src[i + 3] &= 0x3F;   // keep floats finite
            const std::string p3 = dir + "/fb3_" + c.name + ".tif", p2 = dir + "/fb2_" + c.name + ".tif";
            step(c.name, "fallback", "write fixtures");
            bool wrote;
            if(c.comp) wrote = !writeTiffParallelWrapper(c.x, c.y, fz, p3.c_str(), src.data(), c.bits, 0, 8, "w", false, std::string(c.comp), c.fmt, 0)
                            && !writeTiffParallelWrapper(c.x, c.y, 1, p2.c_str(), src.data(), c.bits, 0, 8, "w", false, std::string(c.comp), c.fmt, 0);
            else       wrote = writePlainTiff(p3, src.data(), c.x, c.y, fz, c.spp, c.bits)
                            && writePlainTiff(p2, src.data(), c.x, c.y, 1, c.spp, c.bits);
            total++;
            if(!wrote){ std::printf("FAIL  %-14s fallback (fixture write)\n", c.name); failures++; continue; }

            const std::vector<uint8_t> all(src.begin(), src.end());
            const std::vector<uint8_t> tail(src.begin() + slice, src.end());          // slices 1..2
            const std::vector<uint8_t> first(src.begin(), src.begin() + slice);       // slice 0
            step(c.name, "fallback", "3D no-flip / flip / z-range");
            const bool b3  = fallbackMatches(false, p3, c.x, c.y, fz, c.spp, c.bits, 0, false, all)
                          && fallbackMatches(false, p3, c.x, c.y, fz, c.spp, c.bits, 0, true, flipped(src.data(), c.x, c.y, fz, c.spp, es))
                          && fallbackMatches(false, p3, c.x, c.y, 2, c.spp, c.bits, 1, false, tail)
                          && fallbackMatches(false, p3, c.x, c.y, 2, c.spp, c.bits, 1, true, flipped(src.data() + slice, c.x, c.y, 2, c.spp, es));
            step(c.name, "fallback", "2D no-flip / flip");
            const bool b2  = fallbackMatches(true, p2, c.x, c.y, 1, c.spp, c.bits, 0, false, first)
                          && fallbackMatches(true, p2, c.x, c.y, 1, c.spp, c.bits, 0, true, flipped(src.data(), c.x, c.y, 1, c.spp, es));
            // The normal readers must agree on the same files (RGB fixtures included).
            step(c.name, "fallback", "normal readers");
            void* nf = readTiffParallelWrapperNoXYFlip(p3.c_str(), {});
            void* fl = readTiffParallelWrapper(p3.c_str());
            const std::vector<uint8_t> f3 = flipped(src.data(), c.x, c.y, fz, c.spp, es);
            const bool rd = nf && fl && std::memcmp(nf, all.data(), all.size()) == 0 && std::memcmp(fl, f3.data(), f3.size()) == 0;
            free(nf); free(fl);
            std::remove(p3.c_str()); std::remove(p2.c_str());
            if(b3 && b2 && rd) std::printf("PASS  %-14s fallback\n", c.name);
            else { std::printf("FAIL  %-14s fallback  (3D=%d 2D=%d readers=%d)\n", c.name, (int)b3, (int)b2, (int)rd); failures++; }
        }
    }

    // ---- Short strips. Flip reads decode runs of short strips and transpose
    // each run at once (stripsPerTranspose). Odd heights leave a partial last
    // strip and a partial last run. Wide uncompressed single-strip images are
    // split by libtiff into one-row strips on read, including RGB.
    {
        struct SS { const char* name; uint64_t x, y, z, spp, bits; uint16_t fmt; const char* comp; };
        const SS sss[] = {
            {"u8-none-rps3",    40,   41, 3, 1,  8, 1, "none"},
            {"u16-lzw-rps3",    40,   41, 3, 1, 16, 1, "lzw"},
            {"f32-none-rps3",   40,   41, 3, 1, 32, 3, "none"},
            {"f64-zstd-rps3",   40,   41, 3, 1, 64, 3, "zstd"},
            {"u16-onerow",    4100,   37, 2, 1, 16, 1, nullptr},
            {"rgb8-onerow",   1500,   37, 2, 3,  8, 1, nullptr},
        };
        std::mt19937 srng(24680u);
        std::uniform_int_distribution<int> sbyte(0, 255);
        for(const SS& c : sss){
            total++;
            const uint64_t es = c.bits/8, slice = c.x*c.y*c.spp*es;
            std::vector<uint8_t> src(slice*c.z);
            for(auto& v8 : src) v8 = (uint8_t)sbyte(srng);
            if(c.bits == 32) for(uint64_t i = 0; i < src.size(); i += 4) src[i + 3] &= 0x3F;   // keep floats finite
            if(c.bits == 64) for(uint64_t i = 0; i < src.size(); i += 8) src[i + 7] &= 0x3F;
            const std::string p3 = dir + "/ss3_" + c.name + ".tif", p2 = dir + "/ss2_" + c.name + ".tif";
            step(c.name, "short strips", "write fixtures");
            bool ok = c.comp ? !writeTiffParallelWrapper(c.x, c.y, c.z, p3.c_str(), src.data(), c.bits, 0, 3, "w", false, std::string(c.comp), c.fmt, 0)
                               && !writeTiffParallelWrapper(c.x, c.y, 1, p2.c_str(), src.data(), c.bits, 0, 3, "w", false, std::string(c.comp), c.fmt, 0)
                             : writePlainTiff(p3, src.data(), c.x, c.y, c.z, c.spp, c.bits)
                               && writePlainTiff(p2, src.data(), c.x, c.y, 1, c.spp, c.bits);
            step(c.name, "short strips", "3D, 2D and z-range reads, both layouts");
            struct Read { const std::string* path; std::vector<uint64_t> range; uint64_t first, count; };
            const Read reads[] = {{&p3, {}, 0, c.z}, {&p3, {1, c.z}, 1, c.z - 1}, {&p3, {1}, 1, 1}, {&p2, {}, 0, 1}};
            for(const Read& r : reads){
                if(!ok) break;
                const uint8_t* want = src.data() + r.first*slice;
                const std::vector<uint8_t> wantFlip = flipped(want, c.x, c.y, r.count, c.spp, es);
                void* nf = readTiffParallelWrapperNoXYFlip(r.path->c_str(), r.range);
                void* fl = readTiffParallelWrapper(r.path->c_str(), r.range);
                ok = nf && fl && std::memcmp(nf, want, r.count*slice) == 0
                     && std::memcmp(fl, wantFlip.data(), wantFlip.size()) == 0;
                free(nf); free(fl);
            }
            std::remove(p3.c_str()); std::remove(p2.c_str());
            if(ok) std::printf("PASS  %-14s short strips\n", c.name);
            else { std::printf("FAIL  %-14s short strips\n", c.name); failures++; }
        }
    }

    // ---- Many slices, few threads. With more slices than threads each thread
    // reads its own block and then takes slices from the back of the others
    // (Linux), so every slice must still be read exactly once, in its place.
    {
        struct MS { const char* name; const char* comp; };
        const MS mss[] = {{"u16-none-37z", "none"}, {"u16-lzw-37z", "lzw"}};
        const uint64_t mx = 24, my = 17, mz = 37, slice = mx*my;
        std::vector<uint16_t> ms(slice*mz);
        for(uint64_t i = 0; i < ms.size(); i++) ms[i] = (uint16_t)((i*31 + 7) % 65000);
        const std::vector<uint8_t> wantFlip = flipped((const uint8_t*)ms.data(), mx, my, mz, 1, 2);
        const std::vector<uint8_t> wantRangeFlip = flipped((const uint8_t*)(ms.data() + 3*slice), mx, my, 27, 1, 2);
        const int prevThreads = omp_get_max_threads();
        for(const MS& c : mss){
            total++;
            const std::string mp = dir + "/many_" + c.name + ".tif";
            step(c.name, "many slices", "write fixture");
            bool ok = !writeTiffParallelWrapper(mx, my, mz, mp.c_str(), ms.data(), 16, 0, 5, "w", false, std::string(c.comp), 1, 0);
            const int threads[] = {2, 3, 5, prevThreads};
            for(int t : threads){
                if(!ok) break;
                omp_set_num_threads(t);
                step(c.name, "many slices", "full and z-range reads, both layouts");
                void* nf = readTiffParallelWrapperNoXYFlip(mp.c_str(), {});
                void* fl = readTiffParallelWrapper(mp.c_str());
                void* rg = readTiffParallelWrapperNoXYFlip(mp.c_str(), {3, 30});
                void* rf = readTiffParallelWrapper(mp.c_str(), {3, 30});
                ok = nf && fl && rg && rf
                     && std::memcmp(nf, ms.data(), ms.size()*2) == 0 && std::memcmp(fl, wantFlip.data(), wantFlip.size()) == 0
                     && std::memcmp(rg, ms.data() + 3*slice, 27*slice*2) == 0 && std::memcmp(rf, wantRangeFlip.data(), wantRangeFlip.size()) == 0;
                free(nf); free(fl); free(rg); free(rf);
            }
            omp_set_num_threads(prevThreads);
            std::remove(mp.c_str());
            if(ok) std::printf("PASS  %-14s many slices\n", c.name);
            else { std::printf("FAIL  %-14s many slices\n", c.name); failures++; }
        }
    }

    // ---- Big-endian uncompressed stacks. Each page is larger than libtiff's
    // ~8 KB strip size, so libtiff splits it into short strips and the readers
    // copy them straight from the file (readRawStrips), swapping bytes the way
    // libtiff would.
    {
        struct BE { const char* name; uint64_t spp, bits; };
        const BE bes[] = {{"be-u8", 1, 8}, {"be-u16", 1, 16}, {"be-32bit", 1, 32}, {"be-64bit", 1, 64}, {"be-rgb16", 3, 16}};
        const uint64_t bx = 300, by = 41, bz = 3;
        std::mt19937 brng(13579u);
        std::uniform_int_distribution<int> bbyte(0, 255);
        for(const BE& c : bes){
            total++;
            const uint64_t es = c.bits/8, slice = bx*by*c.spp*es;
            std::vector<uint8_t> src(slice*bz);
            for(auto& v8 : src) v8 = (uint8_t)bbyte(brng);
            const std::string bp = dir + "/" + c.name + ".tif";
            step(c.name, "big-endian", "write fixture");
            bool ok = writePlainTiff(bp, src.data(), bx, by, bz, c.spp, c.bits, true);
            step(c.name, "big-endian", "full, z-range and single-slice reads, both layouts");
            struct Read { std::vector<uint64_t> range; uint64_t first, count; };
            const Read reads[] = {{{}, 0, bz}, {{1, bz}, 1, bz - 1}, {{2}, 2, 1}};
            for(const Read& r : reads){
                if(!ok) break;
                const uint8_t* want = src.data() + r.first*slice;
                const std::vector<uint8_t> wantFlip = flipped(want, bx, by, r.count, c.spp, es);
                void* nf = readTiffParallelWrapperNoXYFlip(bp.c_str(), r.range);
                void* fl = readTiffParallelWrapper(bp.c_str(), r.range);
                ok = nf && fl && std::memcmp(nf, want, r.count*slice) == 0
                     && std::memcmp(fl, wantFlip.data(), wantFlip.size()) == 0;
                free(nf); free(fl);
            }
            std::remove(bp.c_str());
            if(ok) std::printf("PASS  %-14s big-endian\n", c.name);
            else { std::printf("FAIL  %-14s big-endian\n", c.name); failures++; }
        }

        // Strips stored out of order cannot be copied as one block.
        total++;
        const uint64_t rx = 300, ry = 37, rz = 3, rslice = rx*ry*2;
        std::vector<uint8_t> rsrc(rslice*rz);
        for(auto& v8 : rsrc) v8 = (uint8_t)bbyte(brng);
        const std::string rp = dir + "/reversed_strips.tif";
        step("reversed", "strip order", "write + reads");
        bool rok = writeReversedStripsTiff(rp, rsrc.data(), rx, ry, rz, 16, 4);
        for(int flip = 0; rok && flip < 2; flip++){
            const std::vector<uint8_t> want = flip ? flipped(rsrc.data(), rx, ry, rz, 1, 2) : rsrc;
            const std::vector<uint8_t> want1 = flip ? flipped(rsrc.data() + rslice, rx, ry, 1, 1, 2)
                                                    : std::vector<uint8_t>(rsrc.begin() + rslice, rsrc.begin() + 2*rslice);
            void* r = flip ? readTiffParallelWrapper(rp.c_str()) : readTiffParallelWrapperNoXYFlip(rp.c_str(), {});
            void* r1 = flip ? readTiffParallelWrapper(rp.c_str(), {1}) : readTiffParallelWrapperNoXYFlip(rp.c_str(), {1});
            rok = r && r1 && std::memcmp(r, want.data(), want.size()) == 0 && std::memcmp(r1, want1.data(), want1.size()) == 0;
            free(r); free(r1);
        }
        std::remove(rp.c_str());
        if(rok) std::printf("PASS  %-14s strip order\n", "reversed");
        else { std::printf("FAIL  %-14s strip order\n", "reversed"); failures++; }
    }

    // ---- One OpenMP thread. Single-image reads used to take a separate raw-read
    // path there, which always returned slice 0 of an uncompressed stack.
    {
        total++;
        const uint64_t sx = 40, sy = 24, sz = 4, slice = sx*sy;
        std::vector<uint16_t> st(slice*sz);
        for(uint64_t i = 0; i < st.size(); i++) st[i] = (uint16_t)((i*7 + 3) % 50000);
        const std::string sp = dir + "/one_thread.tif";
        step("one-thread", "none", "write fixture");
        bool ok = writePlainTiff(sp, (const uint8_t*)st.data(), sx, sy, sz, 1, 16);
        const int prevThreads = omp_get_max_threads();
        omp_set_num_threads(1);
        step("one-thread", "none", "single-slice reads, both layouts");
        for(uint64_t k = 0; ok && k < sz; k++){
            const uint16_t* want = st.data() + k*slice;
            const std::vector<uint8_t> wantFlip = flipped((const uint8_t*)want, sx, sy, 1, 1, 2);
            void* one = readTiffParallelWrapperNoXYFlip(sp.c_str(), {k});
            void* range = readTiffParallelWrapperNoXYFlip(sp.c_str(), {k, k + 1});
            void* flip = readTiffParallelWrapper(sp.c_str(), {k, k + 1});
            ok = one && range && flip
                 && std::memcmp(one, want, slice*2) == 0 && std::memcmp(range, want, slice*2) == 0
                 && std::memcmp(flip, wantFlip.data(), wantFlip.size()) == 0;
            free(one); free(range); free(flip);
        }
        step("one-thread", "none", "full read");
        void* all = ok ? readTiffParallelWrapperNoXYFlip(sp.c_str(), {}) : nullptr;
        ok = all && std::memcmp(all, st.data(), st.size()*2) == 0;
        free(all);
        omp_set_num_threads(prevThreads);
        std::remove(sp.c_str());
        if(ok) std::printf("PASS  %-14s one thread\n", "u16-none");
        else { std::printf("FAIL  %-14s one thread  (single-slice or full read wrong)\n", "u16-none"); failures++; }
    }

    // ---- Writer layouts. MATLAB-layout input (column-major, transposed strip by
    // strip as it is written) must give the same file as row-major input, a
    // single-threaded write must give the same file as a parallel one, and the
    // file must read back to the source.
    {
        struct WL { const char* name; uint64_t x, y, z, bits; uint16_t fmt; const char* comp; uint64_t strip, tile; };
        const WL wls[] = {
            {"u8-none-s7",    40, 41, 3,  8, 1, "none",   7,  0},
            {"u16-lzw-s512", 333, 77, 4, 16, 1, "lzw",  512,  0},
            {"f32-zstd-s5",   61, 29, 3, 32, 3, "zstd",   5,  0},
            {"f64-lzw-t16",   50, 37, 2, 64, 3, "lzw",  512, 16},
            {"u16-none-t32",  70, 45, 3, 16, 1, "none", 512, 32},
            {"u8-zstd-t16",   33, 70, 2,  8, 1, "zstd", 512, 16},
        };
        std::mt19937 wrng(424242u);
        std::uniform_int_distribution<int> wbyte(0, 255);
        const int prevThreads = omp_get_max_threads();
        for(const WL& c : wls){
            total++;
            const uint64_t es = c.bits/8;
            std::vector<uint8_t> rm(c.x*c.y*c.z*es);
            for(auto& v8 : rm) v8 = (uint8_t)(wbyte(wrng) & 0x3F);   // compressible, and floats stay finite
            const std::vector<uint8_t> cm = flipped(rm.data(), c.x, c.y, c.z, 1, es);
            const std::string pa = dir + "/wl_row_" + c.name + ".tif", pb = dir + "/wl_matlab_" + c.name + ".tif",
                              pc = dir + "/wl_one_" + c.name + ".tif";
            step(c.name, "writer layouts", "row-major, MATLAB-layout and one-thread writes");
            bool ok = !writeTiffParallelWrapper(c.x, c.y, c.z, pa.c_str(), rm.data(), c.bits, 0, c.strip, "w", false, std::string(c.comp), c.fmt, c.tile)
                      && !writeTiffParallelWrapper(c.x, c.y, c.z, pb.c_str(), cm.data(), c.bits, 0, c.strip, "w", true, std::string(c.comp), c.fmt, c.tile);
            omp_set_num_threads(1);
            ok = ok && !writeTiffParallelWrapper(c.x, c.y, c.z, pc.c_str(), cm.data(), c.bits, 0, c.strip, "w", true, std::string(c.comp), c.fmt, c.tile);
            omp_set_num_threads(prevThreads);
            const std::vector<uint8_t> fa = readFileBytes(pa), fb = readFileBytes(pb), fc = readFileBytes(pc);
            ok = ok && !fa.empty() && fa == fb && fa == fc;
            void* back = ok ? readTiffParallelWrapperNoXYFlip(pa.c_str(), {}) : nullptr;
            ok = ok && back && std::memcmp(back, rm.data(), rm.size()) == 0;
            free(back);
            std::remove(pa.c_str()); std::remove(pb.c_str()); std::remove(pc.c_str());
            if(ok) std::printf("PASS  %-14s writer layouts\n", c.name);
            else { std::printf("FAIL  %-14s writer layouts  (files differ or read back wrong)\n", c.name); failures++; }
        }
    }

    // ---- Automatic strip size (strip size 0, what the Python and MATLAB writers
    // pass). 2D images and short stacks get smaller strips so more threads can
    // compress them; tall stacks keep 512 rows. Only the image size decides, so
    // one thread and many must give the same file, and it must read back.
    {
        struct AS { const char* name; uint64_t x, y, z, bits; const char* comp; uint64_t rows; };
        const AS cases[] = {
            {"auto-2d",    2048, 2048,   1, 16, "lzw",   16},   // 8 rows would give 256 strips; 64 KB minimum
            {"auto-short", 2000, 1500,   3, 16, "zstd",  18},   // 86 strips per slice
            {"auto-tall",   256,  700, 260,  8, "none", 512},   // already enough strips
        };
        std::mt19937 arng(77u);
        const int prevThreads = omp_get_max_threads();
        for(const AS& c : cases){
            total++;
            const uint64_t es = c.bits/8;
            std::vector<uint8_t> src(c.x*c.y*c.z*es);
            for(auto& v8 : src) v8 = (uint8_t)(arng() & 0x3F);
            const std::string pa = dir + "/" + c.name + "_n.tif", pb = dir + "/" + c.name + "_1.tif";
            step(c.name, "automatic strips", "strip size 0 at full and one thread, read back both ways");
            bool ok = !writeTiffParallelWrapper(c.x, c.y, c.z, pa.c_str(), src.data(), c.bits, 0, 0, "w", false, std::string(c.comp), 1, 0);
            omp_set_num_threads(1);
            ok = ok && !writeTiffParallelWrapper(c.x, c.y, c.z, pb.c_str(), src.data(), c.bits, 0, 0, "w", false, std::string(c.comp), 1, 0);
            omp_set_num_threads(prevThreads);
            const std::vector<uint8_t> fa = readFileBytes(pa), fb = readFileBytes(pb);
            const uint64_t rows = firstRowsPerStrip(fa);
            ok = ok && !fa.empty() && fa == fb && rows == c.rows;
            void* back = ok ? readTiffParallelWrapperNoXYFlip(pa.c_str(), {}) : nullptr;
            ok = ok && back && std::memcmp(back, src.data(), src.size()) == 0;
            free(back);
            if(ok){
                const std::vector<uint8_t> cm = flipped(src.data(), c.x, c.y, c.z, 1, es);
                void* fl = readTiffParallelWrapper(pa.c_str());
                ok = fl && std::memcmp(fl, cm.data(), cm.size()) == 0;
                free(fl);
            }
            std::remove(pa.c_str()); std::remove(pb.c_str());
            if(ok) std::printf("PASS  %-14s automatic strips (%llu rows)\n", c.name, (unsigned long long)rows);
            else { std::printf("FAIL  %-14s automatic strips  (%llu rows per strip, expected %llu; or the files differ or read back wrong)\n",
                               c.name, (unsigned long long)rows, (unsigned long long)c.rows); failures++; }
        }
    }

    // ---- Short stacks (a few slices with many strips each) are read slice by
    // slice with every thread instead of one thread per slice. Grayscale stacks
    // written by the library, an RGB fixture, and a z-range must match the
    // source in both layouts.
    {
        const int prevThreads = omp_get_max_threads();
        omp_set_num_threads(8);   // 2 x slices <= threads, so the slice-by-slice path is taken
        struct SS { const char* name; uint64_t x, y, z, spp, bits; const char* comp; };
        // Slices must be at least 4 MB (16 MB uncompressed) to be read this way.
        const SS cases[] = {
            {"short-u16-lzw",  2048, 1024, 3, 1, 16, "lzw"},
            {"short-u8-none",  4096, 4096, 3, 1,  8, "none"},
            {"short-rgb",      2400, 2400, 2, 3,  8, nullptr},   // fixture, one strip per page split by libtiff
        };
        std::mt19937 srng(31u);
        for(const SS& c : cases){
            total++;
            const uint64_t es = c.bits/8, slice = c.x*c.y*c.spp*es;
            std::vector<uint8_t> src(slice*c.z);
            for(auto& v8 : src) v8 = (uint8_t)srng();
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "short stacks", "read slice by slice in both layouts and a z-range");
            bool ok = c.comp ? !writeTiffParallelWrapper(c.x, c.y, c.z, path.c_str(), src.data(), c.bits, 0, 64, "w", false, std::string(c.comp), 1, 0)
                             : writePlainTiff(path, src.data(), c.x, c.y, c.z, c.spp, c.bits);
            void* rm = ok ? readTiffParallelWrapperNoXYFlip(path.c_str(), {}) : nullptr;
            ok = ok && rm && std::memcmp(rm, src.data(), src.size()) == 0;
            free(rm);
            void* fl = ok ? readTiffParallelWrapper(path.c_str()) : nullptr;
            if(fl){
                const std::vector<uint8_t> cm = flipped(src.data(), c.x, c.y, c.z, c.spp, es);
                ok = std::memcmp(fl, cm.data(), cm.size()) == 0;
            }
            else ok = false;
            free(fl);
            void* part = ok ? readTiffParallelWrapperNoXYFlip(path.c_str(), {1, c.z}) : nullptr;
            ok = ok && part && std::memcmp(part, src.data() + slice, slice*(c.z - 1)) == 0;
            free(part);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-14s short stacks\n", c.name);
            else { std::printf("FAIL  %-14s short stacks  (read back wrong)\n", c.name); failures++; }
        }
        omp_set_num_threads(prevThreads);
    }

    // ---- Metadata in one pass: getTiffInfo must give the values the
    // per-value helpers give (each opening the file), for strips, tiles, chunky
    // and planar color, ImageJ stacks in both byte orders and a deep stack.
    {
        struct MD { const char* name; bool imageJ; uint64_t x, y, z, spp, bits; uint16_t fmt, comp; uint32_t rps, tile; bool planar, be; };
        const MD mds[] = {
            {"md-strips", false, 40, 30,   6, 1, 16, 1, COMPRESSION_LZW,            7,  0, false, false},
            {"md-tiles",  false, 40, 30,   5, 1, 32, 3, COMPRESSION_ZSTD,           0, 16, false, false},
            {"md-planar", false, 40, 30,   3, 3,  8, 1, COMPRESSION_ADOBE_DEFLATE,  9,  0, true,  false},
            {"md-rgba",   false, 40, 30,   4, 4,  8, 1, COMPRESSION_NONE,          30,  0, false, true},
            {"md-signed", false, 40, 30,   1, 1, 16, 2, COMPRESSION_NONE,          30,  0, false, false},
            {"md-deep",   false,  8,  8, 300, 1, 16, 1, COMPRESSION_NONE,           8,  0, false, false},
            {"md-ij-le",  true,  40, 30,   6, 1, 16, 1, COMPRESSION_NONE,           0,  0, false, false},
            {"md-ij-be",  true,  40, 30,   4, 3,  8, 1, COMPRESSION_NONE,           0,  0, false, true},
        };
        for(const MD& c : mds){
            total++;
            const std::string path = dir + "/" + c.name + ".tif";
            std::vector<uint8_t> src(c.x*c.y*c.z*c.spp*(c.bits/8));
            for(size_t i = 0; i < src.size(); i++) src[i] = (uint8_t)(i*131 + 7);
            step(c.name, "metadata", "write fixture");
            const bool made = c.imageJ ? writeImageJTiff(path, src.data(), c.x, c.y, c.z, c.spp, c.bits, c.be)
                                       : writeLibtiff(path, src.data(), c.x, c.y, c.z, c.spp, c.bits, c.fmt, c.comp, c.rps, c.tile, c.planar, c.be);
            TiffInfo info;
            bool ok = made && !getTiffInfo(path.c_str(), info);
            step(c.name, "metadata", "compare with the helpers");
            uint64_t* dims = ok ? getImageSize(path.c_str()) : NULL;
            TIFF* tif = ok ? TIFFOpen(path.c_str(), "r") : NULL;
            ok = ok && dims && tif;
            if(ok){
                uint32_t rps = 0;
                uint16_t comp = COMPRESSION_NONE, pc = PLANARCONFIG_CONTIG;
                TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rps);
                TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &comp);
                TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &pc);
                const bool tiled = TIFFIsTiled(tif);
                const uint64_t spp = getSamplesPerPixel(path.c_str());
                const bool planar = spp > 1 && pc == PLANARCONFIG_SEPARATE;
                const bool ij = !tiled && !planar && isImageJIm(path.c_str());
                const uint64_t ijImages = imageJImGetZ(path.c_str());
                ok = info.x == dims[1] && info.y == dims[0] && info.z == dims[2]
                  && info.directories == getImageSizeZ(path.c_str())
                  && info.z == (ij && ijImages ? ijImages : info.directories) && info.z == c.z
                  && info.bits == getDataType(path.c_str()) && info.samples == spp
                  && info.sampleFormat == getSampleFormat(path.c_str())
                  && info.stripSize == rps && info.compression == comp
                  && info.tiled == tiled && info.planar == planar
                  && info.imageJ == ij && info.imageJ == c.imageJ && info.imageJImages == ijImages;
                // Where each directory starts, as libtiff finds it walking there
                ok = ok && info.offsets.size() == info.directories;
                for(uint64_t d = 0; ok && d < info.directories; d++)
                    ok = TIFFSetDirectory(tif, (tdir_t)d) && TIFFCurrentDirOffset(tif) == info.offsets[d];
            }
            if(tif) TIFFClose(tif);
            free(dims);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-16s metadata in one pass\n", c.name);
            else { std::printf("FAIL  %-16s metadata in one pass  (differs from the helpers)\n", c.name); failures++; }
        }
    }

    // ---- getImageSize's z is the slices the readers read: an ImageJ stack's
    // images= count (it counted the stack's one directory, so that a caller
    // sizing a volume by it read or wrote one slice), the directories of a file
    // the ImageJ reader does not read although it has an ImageJ description (more
    // than one directory, compressed, tiled), for strips and both byte orders.
    {
        struct ZS { const char* name; int kind; uint64_t z, images; uint16_t comp; uint32_t tile; bool be; uint64_t spp = 1; bool planar = false; };
        // kind 0: an ImageJ stack (writeImageJTiff); 1: written by libtiff with an ImageJ description
        const ZS zss[] = {
            {"zs-ij-le",       0, 5, 5, COMPRESSION_NONE, 0,  false},
            {"zs-ij-be",       0, 7, 7, COMPRESSION_NONE, 0,  true},
            {"zs-ij-dirs",     1, 3, 7, COMPRESSION_NONE, 0,  false},
            {"zs-ij-lzw",      1, 1, 5, COMPRESSION_LZW,  0,  false},
            {"zs-ij-lzw-dirs", 1, 4, 9, COMPRESSION_LZW,  0,  false},
            {"zs-ij-tiled",    1, 1, 5, COMPRESSION_NONE, 16, false},
            // (planar RGB, one uncompressed directory: not an ImageJ stack the ImageJ reader reads, so 1 slice)
            {"zs-ij-planar",   1, 1, 5, COMPRESSION_NONE, 0,  false, 3, true},
        };
        const uint64_t zx = 40, zy = 30;
        for(const ZS& c : zss){
            total++;
            const std::string path = dir + "/" + c.name + ".tif";
            std::vector<uint16_t> src(zx*zy*c.z*c.spp);
            for(size_t i = 0; i < src.size(); i++) src[i] = (uint16_t)(i*40503u + 11);
            const std::string desc = "ImageJ=1.11a\nimages=" + std::to_string(c.images) + "\nslices=" + std::to_string(c.images) + "\n";
            step(c.name, "getImageSize", "write fixture");
            const bool made = c.kind == 0 ? writeImageJTiff(path, (const uint8_t*)src.data(), zx, zy, c.z, 1, 16, c.be)
                                          : writeLibtiff(path, (const uint8_t*)src.data(), zx, zy, c.z, c.spp, 16, 1, c.comp, 8, c.tile, c.planar,
                                                         c.be, PREDICTOR_NONE, FILLORDER_MSB2LSB, 0, desc.c_str());
            step(c.name, "getImageSize", "size and read");
            uint64_t* dims = made ? getImageSize(path.c_str()) : nullptr;
            TiffInfo info;
            const bool gotInfo = made && !getTiffInfo(path.c_str(), info);
            void* back = gotInfo && dims && dims[2] == c.z ? readTiffParallelWrapperNoXYFlip(path.c_str(), {}) : nullptr;
            const bool ok = dims && gotInfo && back && dims[0] == zy && dims[1] == zx && dims[2] == c.z && info.z == dims[2]
                            && std::memcmp(back, src.data(), src.size()*2) == 0;
            const uint64_t gz = dims ? dims[2] : 0;
            free(back);
            free(dims);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-16s getImageSize z = %llu, the slices read\n", c.name, (unsigned long long)c.z);
            else { std::printf("FAIL  %-16s getImageSize z = %llu, not the %llu slices read\n", c.name, (unsigned long long)gz, (unsigned long long)c.z); failures++; }
        }
    }

    // ---- Where the directories start (TiffInfo::offsets). Reads given them read
    // what reads without them do: whole stacks, slice ranges and single slices
    // near the end, in both layouts, with one thread and every thread. And they
    // are what the readers go by: with two directories' starts swapped, a read
    // of one of the slices returns the other.
    {
        total++;
        const uint64_t ox = 64, oy = 48, oz = 150, sliceBytes = ox*oy*2;
        std::vector<uint16_t> src(ox*oy*oz);
        for(uint64_t i = 0; i < src.size(); i++) src[i] = (uint16_t)((i*2654435761u) >> 7);
        const std::string path = dir + "/offsets.tif";
        step("offsets", "dirs", "write + reads with and without the starts");
        TiffInfo info;
        bool ok = writeLibtiff(path, (const uint8_t*)src.data(), ox, oy, oz, 1, 16, 1, COMPRESSION_LZW, 24, 0, false, false)
                  && !getTiffInfo(path.c_str(), info) && info.offsets.size() == oz;
        TiffInfo walk = info;
        walk.offsets.clear();
        const int prevThreads = omp_get_max_threads();
        const std::vector<std::vector<uint64_t>> ranges = {{}, {140, 150}, {149}, {75}};
        for(int t : {1, prevThreads})
            for(const std::vector<uint64_t>& r : ranges)
                for(uint8_t flip = 0; flip < 2 && ok; flip++){
                    omp_set_num_threads(t);
                    void* a = readTiffParallelInfo(path.c_str(), info, NULL, flip, r);
                    void* b = readTiffParallelInfo(path.c_str(), walk, NULL, flip, r);
                    const uint64_t n = (r.empty() ? oz : r.size() == 2 ? r[1] - r[0] : 1)*sliceBytes;
                    ok = a && b && std::memcmp(a, b, n) == 0
                         && (flip || std::memcmp(a, (const uint8_t*)src.data() + (r.empty() ? 0 : r[0])*sliceBytes, n) == 0);
                    free(a); free(b);
                }
        omp_set_num_threads(prevThreads);
        step("offsets", "dirs", "swapped starts");
        bool used = false;
        if(ok){
            TiffInfo swapped = info;
            std::swap(swapped.offsets[100], swapped.offsets[101]);
            void* s = readTiffParallelInfo(path.c_str(), swapped, NULL, 0, {100});
            used = s && std::memcmp(s, (const uint8_t*)src.data() + 101*sliceBytes, sliceBytes) == 0;
            free(s);
        }
        std::remove(path.c_str());
        if(ok && used) std::printf("PASS  %-16s directory starts\n", "offsets");
        else { std::printf("FAIL  %-16s directory starts  (reads=%d used=%d)\n", "offsets", (int)ok, (int)used); failures++; }
    }

    // ---- Per-slice destinations: readTiffParallelInfo reading each slice into
    // an allocation of its own. The allocations are poisoned (values the data
    // never takes) and guarded on both sides, and given in the reverse of the
    // order they were made in, so that a slice written at another's address, as
    // if the slices were contiguous, past its end, or not at all, is caught.
    // The first slice's allocation also has room after it for the rest of the
    // read, which a reader taking the slices to follow the first writes over
    // (and fails the check) instead of over the heap.
    // Every reader path: strips decoded or copied raw, runs of one-row strips,
    // tiles, chunky and planar color, planar tiles, a single image, stacks of
    // a few large slices (read slice by slice, or in pieces), the ImageJ reader,
    // and the scanline fallbacks (a stack whose first directory has three
    // strips and the others one, which the strip readers cannot read); both
    // layouts, whole and as slice ranges, with 1, 3 and 8 threads and every
    // thread. Destinations that do not fit the read are refused.
    {
        // kind 0: written by libtiff; 1: an ImageJ stack (big-endian above 8
        // bits); 2: libtiff, with one strip in every directory after the first
        struct PS { const char* name; uint64_t x, y, z, spp, bits; uint16_t comp; uint32_t rps, tile; bool planar; int kind; };
        const PS psCases[] = {
            {"ps-u16-lzw",        40,   24, 9, 1, 16, COMPRESSION_LZW,   8,  0, false, 0},
            {"ps-u8-none",        40,   24, 9, 1,  8, COMPRESSION_NONE,  8,  0, false, 0},
            {"ps-f32-zstd",       40,   24, 9, 1, 32, COMPRESSION_ZSTD,  8,  0, false, 0},
            {"ps-f64-rows",       37,   29, 6, 1, 64, COMPRESSION_LZW,   1,  0, false, 0},
            {"ps-u16-tiled",      40,   24, 9, 1, 16, COMPRESSION_LZW,   0, 16, false, 0},
            {"ps-rgb16-zstd",     40,   24, 5, 3, 16, COMPRESSION_ZSTD,  8,  0, false, 0},
            {"ps-rgb8-tiled",     40,   24, 5, 3,  8, COMPRESSION_NONE,  0, 16, false, 0},
            {"ps-rgb8-planar",    40,   24, 5, 3,  8, COMPRESSION_LZW,   8,  0, true,  0},
            {"ps-rgba16-ptiled",  40,   24, 5, 4, 16, COMPRESSION_ZSTD,  0, 16, true,  0},
            {"ps-u16-image",      40,   24, 1, 1, 16, COMPRESSION_LZW,   8,  0, false, 0},
            {"ps-u32-two",      1024, 1024, 2, 1, 32, COMPRESSION_LZW,  16,  0, false, 0},
            {"ps-u32-five",     1024, 1024, 5, 1, 32, COMPRESSION_LZW,  16,  0, false, 0},
            {"ps-ij-g16",       1500, 1500, 4, 1, 16, COMPRESSION_NONE,  0,  0, false, 1},
            {"ps-ij-rgb8",        40,   24, 9, 3,  8, COMPRESSION_NONE,  0,  0, false, 1},
            {"ps-fallback-u16",   40,   24, 6, 1, 16, COMPRESSION_LZW,   8,  0, false, 2},
            {"ps-fallback-rgb8",  40,   24, 6, 3,  8, COMPRESSION_ZSTD,  8,  0, true,  2},
        };
        const int prevThreads = omp_get_max_threads();
        std::vector<int> threadCounts = {1, 3, 8};
        if(prevThreads != 1 && prevThreads != 3 && prevThreads != 8) threadCounts.push_back(prevThreads);
        const size_t guard = 64;
        const uint8_t poison = 0xA5;
        auto isPoison = [&](uint8_t v){ return v == poison; };
        for(const PS& c : psCases){
            total++;
            const uint64_t es = c.bits/8, sliceBytes = c.x*c.y*c.spp*es;
            std::vector<uint8_t> src(sliceBytes*c.z);
            uint64_t st = 0x2545F4914F6CDD1Dull ^ (c.x*131 + c.y*7 + c.z*5 + c.bits*3 + c.spp);
            for(uint8_t& b : src){ st = st*6364136223846793005ull + 1442695040888963407ull; b = (uint8_t)(st >> 60); }
            const std::vector<uint8_t> flip = flipped(src.data(), c.x, c.y, c.z, c.spp, es);
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "per-slice", "write fixture");
            const uint16_t fmt = std::strncmp(c.name, "ps-f", 4) == 0 ? SAMPLEFORMAT_IEEEFP : SAMPLEFORMAT_UINT;
            bool made = c.kind == 1 ? writeImageJTiff(path, src.data(), c.x, c.y, c.z, c.spp, c.bits, c.bits > 8)
                                    : writeLibtiff(path, src.data(), c.x, c.y, c.z, c.spp, c.bits, fmt, c.comp, c.rps, c.tile, c.planar,
                                                   false, PREDICTOR_NONE, FILLORDER_MSB2LSB, c.kind == 2 ? (uint32_t)c.y : 0);
            TiffInfo info;
            made = made && !getTiffInfo(path.c_str(), info) && info.z == c.z && (info.imageJ != 0) == (c.kind == 1);
            std::vector<std::vector<uint64_t>> ranges = {{}, {c.z - 1}};
            if(c.z > 2) ranges.push_back({1, c.z - 1});
            if(c.z > 1) ranges.push_back({0});
            std::string bad = made ? "" : " fixture";
            for(int t : threadCounts)
                for(const std::vector<uint64_t>& r : ranges)
                    for(uint8_t fl = 0; fl < 2 && made; fl++){
                        omp_set_num_threads(t);
                        const uint64_t first = r.empty() ? 0 : r[0], count = r.empty() ? c.z : r.size() == 2 ? r[1] - r[0] : 1;
                        std::vector<std::vector<uint8_t>> bufs(count);
                        std::vector<void*> table(count);
                        for(uint64_t k = 0; k < count; k++){
                            bufs[count - 1 - k].assign(guard + sliceBytes + (k ? 0 : count*sliceBytes) + guard, poison);
                            table[k] = bufs[count - 1 - k].data() + guard;
                        }
                        step(c.name, "per-slice", "read");
                        bool good = readTiffParallelInfo(path.c_str(), info, table, fl, r);
                        const std::vector<uint8_t>& want = fl ? flip : src;
                        for(uint64_t k = 0; k < count && good; k++){
                            const std::vector<uint8_t>& b = bufs[count - 1 - k];
                            good = std::memcmp(b.data() + guard, want.data() + (first + k)*sliceBytes, sliceBytes) == 0
                                   && std::all_of(b.begin(), b.begin() + guard, isPoison) && std::all_of(b.begin() + guard + sliceBytes, b.end(), isPoison);
                        }
                        if(!good) bad += std::string(" ") + (fl ? "flip" : "no-flip") + "/" + (r.empty() ? "all" : r.size() == 2 ? "range" : "slice")
                                         + std::to_string(first) + "/" + std::to_string(t) + "t";
                    }
            omp_set_num_threads(prevThreads);
            // Refused, with nothing written: a destination too many or too few,
            // a NULL one, and one not aligned to the samples (above 8 bits)
            if(made && c.kind == 0 && c.z > 2){
                step(c.name, "per-slice", "refusals");
                std::vector<std::vector<uint8_t>> bufs(c.z + 1, std::vector<uint8_t>(guard + sliceBytes + guard, poison));
                std::vector<void*> table(c.z + 1);
                for(uint64_t k = 0; k <= c.z; k++) table[k] = bufs[k].data() + guard;
                std::vector<void*> few(table.begin(), table.begin() + (c.z - 1)), withNull(table.begin(), table.begin() + c.z), skewed = withNull;
                withNull[1] = nullptr;
                skewed[2] = static_cast<uint8_t*>(skewed[2]) + 1;
                bool refused = !readTiffParallelInfo(path.c_str(), info, table, 0, {})
                               && !readTiffParallelInfo(path.c_str(), info, few, 1, {})
                               && !readTiffParallelInfo(path.c_str(), info, withNull, 0, {})
                               && !readTiffParallelInfo(path.c_str(), info, std::vector<void*>(table.begin(), table.begin() + 2), 0, {0, 3})
                               && (es == 1 || !readTiffParallelInfo(path.c_str(), info, skewed, 0, {}));
                for(const std::vector<uint8_t>& b : bufs)
                    refused = refused && std::all_of(b.begin(), b.end(), isPoison);
                if(!refused) bad += " refusals";
            }
            std::remove(path.c_str());
            if(bad.empty()) std::printf("PASS  %-16s per-slice destinations\n", c.name);
            else { std::printf("FAIL  %-16s per-slice destinations (%s)\n", c.name, bad.c_str() + 1); failures++; }
        }
    }

    // ---- The two layouts: mode "wf" writes every directory, and its strip or
    // tile arrays, before the first slice's data (DirectoriesFirst in
    // parallelwritetiff.cpp), mode "wc" each slice's directory after its data;
    // "w" writes the file "wf" writes, on macOS the file "wc" writes.
    // Both read back as the data, whole and as slice ranges, in both layouts,
    // with one thread and every thread, and getTiffInfo finds the same in both:
    // strips and tiles, LZW, zstd and none, gray and RGB, from row-major and
    // MATLAB-layout data, one slice and many; with "wf"'s directories linked
    // slice by slice and 7 at a time (CPPTIFF_LINK_SLICES); "wf"'s file the same
    // byte for byte with every directory written by libtiff instead of copied
    // (CPPTIFF_COPY_DIRECTORIES=0); and then with two slices added to each with
    // "a".
    for(const char* link : {"", "7"}){
#ifdef _WIN32
        _putenv_s("CPPTIFF_LINK_SLICES", link);
#else
        if(*link) setenv("CPPTIFF_LINK_SLICES", link, 1);
        else unsetenv("CPPTIFF_LINK_SLICES");
#endif
        struct DF { const char* name; uint64_t x, y, z, spp, bits; const char* comp; uint64_t tile; bool transpose; };
        const DF dfCases[] = {
            {"df-u16-lzw",   40, 24, 9, 1, 16, "lzw",  0,  false},
            {"df-u8-none",   40, 24, 9, 1,  8, "none", 0,  false},
            {"df-f32-zstd",  40, 24, 9, 1, 32, "zstd", 0,  true},
            {"df-u16-tiled", 40, 24, 5, 1, 16, "lzw",  16, false},
            {"df-rgb8-zstd", 40, 24, 5, 3,  8, "zstd", 0,  false},
            {"df-u16-one",   40, 24, 1, 1, 16, "lzw",  0,  false},
            {"df-u16-many", 33, 17, 600, 1, 16, "none", 0, false},
        };
        const int prevThreads = omp_get_max_threads();
        for(const DF& c : dfCases){
            total++;
            const uint64_t es = c.bits/8, sliceBytes = c.x*c.y*c.spp*es, zAll = c.z + 2;
            std::vector<uint8_t> src(sliceBytes*zAll);
            uint64_t st = 0x9E3779B97F4A7C15ull ^ (c.x*131 + c.y*7 + c.z*5 + c.bits*3 + c.spp);
            for(uint8_t& b : src){ st = st*6364136223846793005ull + 1442695040888963407ull; b = (uint8_t)(st >> 59); }
            // (the stack, then two more slices to add)
            const std::vector<uint8_t> first(src.begin(), src.begin() + sliceBytes*c.z), more(src.begin() + sliceBytes*c.z, src.end());
            const std::vector<uint8_t> flip = flipped(first.data(), c.x, c.y, c.z, c.spp, es);
            const std::vector<uint8_t> flipMore = flipped(more.data(), c.x, c.y, 2, c.spp, es);
            const std::vector<uint8_t> flipAll = flipped(src.data(), c.x, c.y, zAll, c.spp, es);
            const std::string pc = dir + "/" + c.name + "-wc.tif", pf = dir + "/" + c.name + "-wf.tif", pw = dir + "/" + c.name + "-w.tif";
            const uint16_t fmt = c.bits == 32 ? 3 : 1;
            step(c.name, "layouts", "write both ways");
            const std::vector<uint8_t>& in = c.transpose ? flip : first;
            bool ok = !writeTiffParallelWrapper(c.x, c.y, c.z, pc.c_str(), in.data(), c.bits, 0, 8, "wc", c.transpose, c.comp, fmt, c.tile, c.spp)
                      && !writeTiffParallelWrapper(c.x, c.y, c.z, pf.c_str(), in.data(), c.bits, 0, 8, "wf", c.transpose, c.comp, fmt, c.tile, c.spp);
            // ("w": the directories first, but the classic layout on macOS)
            const bool wSame = ok && !writeTiffParallelWrapper(c.x, c.y, c.z, pw.c_str(), in.data(), c.bits, 0, 8, "w", c.transpose, c.comp, fmt, c.tile, c.spp)
#ifdef __APPLE__
                               && readFileBytes(pw) == readFileBytes(pc);
#else
                               && readFileBytes(pw) == readFileBytes(pf);
#endif
            std::remove(pw.c_str());
            const std::string pl = dir + "/" + c.name + "-wl.tif";
#ifdef _WIN32
            _putenv_s("CPPTIFF_COPY_DIRECTORIES", "0");
#else
            setenv("CPPTIFF_COPY_DIRECTORIES", "0", 1);
#endif
            bool same = ok && !writeTiffParallelWrapper(c.x, c.y, c.z, pl.c_str(), in.data(), c.bits, 0, 8, "wf", c.transpose, c.comp, fmt, c.tile, c.spp);
#ifdef _WIN32
            _putenv_s("CPPTIFF_COPY_DIRECTORIES", "");
#else
            unsetenv("CPPTIFF_COPY_DIRECTORIES");
#endif
            same = same && readFileBytes(pl) == readFileBytes(pf) && !readFileBytes(pf).empty();
            std::remove(pl.c_str());
            // The layouts: "wf" every directory before the first slice's data and
            // all the data after the last directory, "wc" each directory after its
            // slice's data
            auto layoutOf = [&](const std::string& f, bool& dirsFirst){
                TIFF* t = TIFFOpen(f.c_str(), "r");
                if(!t) return false;
                uint64_t lastDir = 0, firstDir = UINT64_MAX, minData = UINT64_MAX, dirs = 0;
                do{
                    lastDir = std::max<uint64_t>(lastDir, TIFFCurrentDirOffset(t));
                    firstDir = std::min<uint64_t>(firstDir, TIFFCurrentDirOffset(t));
                    for(uint32_t k = 0; k < TIFFNumberOfStrips(t); k++) minData = std::min<uint64_t>(minData, TIFFGetStrileOffset(t, k));
                    dirs++;
                } while(TIFFReadDirectory(t));
                TIFFClose(t);
                dirsFirst = lastDir < minData;
                return dirs == c.z && (dirsFirst || firstDir > minData);
            };
            bool firstF = false, firstC = true;
            const bool layout = ok && layoutOf(pf, firstF) && layoutOf(pc, firstC) && firstF && !firstC;
            TiffInfo ic, iff;
            ok = ok && !getTiffInfo(pc.c_str(), ic) && !getTiffInfo(pf.c_str(), iff) && iff.z == c.z && iff.x == ic.x && iff.y == ic.y
                 && iff.bits == ic.bits && iff.samples == ic.samples && iff.stripSize == ic.stripSize && iff.compression == ic.compression
                 && iff.tiled == ic.tiled && iff.offsets.size() == c.z && ic.z == c.z;
            const uint64_t a = c.z > 2 ? 1 : 0, e = c.z > 2 ? c.z - 1 : c.z;
            for(const std::string& f : {pf, pc})
                for(int t : {1, prevThreads}){
                    omp_set_num_threads(t);
                    step(c.name, "layouts", "reads");
                    void* nf = ok ? readTiffParallelWrapperNoXYFlip(f.c_str(), {}) : nullptr;
                    void* nr = ok ? readTiffParallelWrapperNoXYFlip(f.c_str(), {a, e}) : nullptr;
                    void* fl = ok ? readTiffParallelWrapper(f.c_str()) : nullptr;
                    void* fr = ok ? readTiffParallelWrapper(f.c_str(), {a, e}) : nullptr;
                    ok = nf && std::memcmp(nf, first.data(), first.size()) == 0
                         && nr && std::memcmp(nr, first.data() + a*sliceBytes, (e - a)*sliceBytes) == 0
                         && fl && std::memcmp(fl, flip.data(), flip.size()) == 0
                         && fr && std::memcmp(fr, flip.data() + a*sliceBytes, (e - a)*sliceBytes) == 0;
                    free(nf); free(nr); free(fl); free(fr);
                }
            omp_set_num_threads(prevThreads);
            // Two slices added to each with "a"
            step(c.name, "layouts", "append");
            const std::vector<uint8_t>& inMore = c.transpose ? flipMore : more;
            bool appended = ok;
            for(const std::string& f : {pf, pc}){
                appended = appended && !writeTiffParallelWrapper(c.x, c.y, 2, f.c_str(), inMore.data(), c.bits, 0, 8, "a", c.transpose, c.comp, fmt, c.tile, c.spp);
                void* nf = appended ? readTiffParallelWrapperNoXYFlip(f.c_str(), {}) : nullptr;
                void* fl = appended ? readTiffParallelWrapper(f.c_str()) : nullptr;
                TiffInfo ia;
                appended = nf && fl && !getTiffInfo(f.c_str(), ia) && ia.z == zAll && std::memcmp(nf, src.data(), src.size()) == 0
                           && std::memcmp(fl, flipAll.data(), flipAll.size()) == 0;
                free(nf); free(fl);
            }
            std::remove(pc.c_str()); std::remove(pf.c_str());
            const std::string how = *link ? std::string(", linked ") + link + " at a time" : "";
            if(ok && layout && same && wSame && appended) std::printf("PASS  %-16s both layouts%s\n", c.name, how.c_str());
            else { std::printf("FAIL  %-16s both layouts%s  (read back=%d layout=%d same as libtiff's=%d w as it should be=%d appended=%d)\n", c.name, how.c_str(), (int)ok, (int)layout, (int)same, (int)wSame, (int)appended); failures++; }
        }
    }
#ifdef _WIN32
    _putenv_s("CPPTIFF_LINK_SLICES", "");
#else
    unsetenv("CPPTIFF_LINK_SLICES");

    // ---- Writes cut short, in both layouts: by a full disk (a file-size limit
    // in this process) and killed (SIGKILL: the test runs itself as the writer,
    // --write-child, and kills it partway). The file must then hold exactly the
    // slices that were finished: getTiffInfo's slices each read back as written,
    // libtiff walks no other directory, and every strip it finds is in the file.
    // Stacks of 2,000 slices of 64 x 64 (whose strips wait in the writer's
    // queue) and of 120 of 512 x 512, LZW; mode "wf" (directories first, as
    // "w" writes them but on macOS) with its slices linked as it links them
    // (1 MB at a time) and one at a time (CPPTIFF_LINK_SLICES=1). Mode "wf"'s
    // files then take two more slices with "a", after those left.
    {
        struct CS { const char* name; uint64_t x, y, z; };
        const CS csCases[] = {{"cut-tiny", 64, 64, 2000}, {"cut-big", 512, 512, 120}};
        struct rlimit oldLimit;
        getrlimit(RLIMIT_FSIZE, &oldLimit);
        void (*oldHandler)(int) = std::signal(SIGXFSZ, SIG_IGN);
        for(const CS& c : csCases)
            for(const char* how : {"w", "w1", "wc"}){
                total++;
                const std::string mode = how[1] == 'c' ? "wc" : "wf";
                if(how[1] == '1') setenv("CPPTIFF_LINK_SLICES", "1", 1);
                else unsetenv("CPPTIFF_LINK_SLICES");
                const std::string f = dir + "/" + c.name + "-" + how + ".tif";
                std::string why;
                uint64_t found = 0;
                bool ok = true;
                // (mode "wf": two slices added with "a" to what is left, which
                // then holds them too, after the slices it held)
                auto addTwo = [&](const std::string& when){
                    if(mode != "wf") return true;
                    std::vector<uint16_t> more(2*c.x*c.y);
                    for(uint64_t k = 0; k < 2; k++){
                        const std::vector<uint16_t> sl = cutSlice(c.x, c.y, found + k);
                        std::memcpy(&more[k*c.x*c.y], sl.data(), sl.size()*2);
                    }
                    uint64_t now = 0;
                    if(writeTiffParallelWrapper(c.x, c.y, 2, f.c_str(), more.data(), 16, 0, 0, "a", false, "lzw", 1, 0)){
                        why = when + ": two slices could not be added to the " + std::to_string(found) + " left";
                        return false;
                    }
                    if(!onlyWholeSlices(f, c.x, c.y, c.z + 2, now, why) || now != found + 2){
                        why = when + ": with two slices added to the " + std::to_string(found) + " left, " + (why.empty() ? std::to_string(now) + " slices" : why);
                        return false;
                    }
                    return true;
                };
                // whole: the file's size, and the time a child takes to make it
                step(c.name, how, "whole");
                const std::vector<uint16_t> data = cutStack(c.x, c.y, c.z);
                ok = !writeTiffParallelWrapper(c.x, c.y, c.z, f.c_str(), data.data(), 16, 0, 0, mode.c_str(), false, "lzw", 1, 0)
                     && onlyWholeSlices(f, c.x, c.y, c.z, found, why) && found == c.z;
                if(!ok) why = "the whole write: " + why;
                FILE* fp = ok ? std::fopen(f.c_str(), "rb") : NULL;
                uint64_t size = 0;
                if(fp){ std::fseek(fp, 0, SEEK_END); size = (uint64_t)std::ftell(fp); std::fclose(fp); }
                // a full disk at 10%, 45% and 80% of the file
                std::string seen;
                for(double frac : {0.10, 0.45, 0.80}){
                    if(!ok) break;
                    step(c.name, how, "disk full");
                    std::remove(f.c_str());
                    struct rlimit lim = oldLimit;
                    lim.rlim_cur = (rlim_t)(size*frac);
                    setrlimit(RLIMIT_FSIZE, &lim);
                    const bool failedAsItShould = writeTiffParallelWrapper(c.x, c.y, c.z, f.c_str(), data.data(), 16, 0, 0, mode.c_str(), false, "lzw", 1, 0) != 0;
                    setrlimit(RLIMIT_FSIZE, &oldLimit);
                    ok = failedAsItShould && onlyWholeSlices(f, c.x, c.y, c.z, found, why, mode == "wc");
                    if(!failedAsItShould) why = "a write past the limit reported success";
                    else if(!ok) why = "disk full at " + std::to_string(frac) + ": " + why;
                    seen += " " + std::to_string(found);
                    ok = ok && addTwo("disk full at " + std::to_string(frac));
                }
                // killed at a quarter, half, three quarters and 95% of a child's run
                const double whole = ok ? runChild(selfPath, f, mode.c_str(), c.x, c.y, c.z, -1) : 0;
                ok = ok && whole > 0 && onlyWholeSlices(f, c.x, c.y, c.z, found, why) && found == c.z;
                for(double frac : {0.25, 0.5, 0.75, 0.95}){
                    if(!ok) break;
                    step(c.name, how, "killed");
                    std::remove(f.c_str());
                    ok = runChild(selfPath, f, mode.c_str(), c.x, c.y, c.z, whole*frac) >= 0;
                    if(!ok) why = "the child failed or crashed before it was killed";
                    ok = ok && onlyWholeSlices(f, c.x, c.y, c.z, found, why, mode == "wc");
                    if(!ok) why = "killed at " + std::to_string(frac) + ": " + why;
                    seen += " " + std::to_string(found);
                    ok = ok && addTwo("killed at " + std::to_string(frac));
                }
                std::remove(f.c_str());
                const std::string label = mode + (how[1] == '1' ? ", linked one at a time" : "");
                if(ok) std::printf("PASS  %-16s cut short, mode %s (slices left:%s)\n", c.name, label.c_str(), seen.c_str());
                else { std::printf("FAIL  %-16s cut short, mode %s  (%s)\n", c.name, label.c_str(), why.c_str()); failures++; }
            }
        unsetenv("CPPTIFF_LINK_SLICES");
        std::signal(SIGXFSZ, oldHandler);
    }
#endif

    // ---- Slices added (mode "a") to files other programs write: classic TIFFs, which stay classic, with the old and new
    // slices right (libtiff took one for a BigTIFF and wrote the link to the new slices over its first strip, and they
    // were never found). What cannot be added is refused with the file as it was: samples of more than 8 bits to a file in
    // the other byte order, slices to an ImageJ stack with one directory (they would hide its others), to a file that is
    // cut short, damaged or no TIFF, or past the 4 GB of a classic file; and one that fails on a full disk leaves the file
    // as it was.
    {
        const uint64_t ax = 40, ay = 24;
        const std::string f = dir + "/append-classic.tif";
        auto put = [&](const std::vector<uint8_t>& b){
            FILE* o = std::fopen(f.c_str(), "wb");
            const bool ok = o && (b.empty() || std::fwrite(b.data(), 1, b.size(), o) == b.size());
            if(o) std::fclose(o);
            return ok;
        };
        auto add = [&](const std::vector<uint8_t>& d, uint64_t z, uint64_t bits, const char* comp, uint64_t tile){
            return writeTiffParallelWrapper(ax, ay, z, f.c_str(), d.data(), bits, 0, 8, "a", false, comp, bits == 64 ? 3 : 1, tile, 1);
        };
        auto pixels = [&](uint64_t z, uint64_t bits){
            std::vector<uint8_t> v(ax*ay*z*(bits/8));
            for(uint64_t i = 0; i < v.size(); i++) v[i] = (uint8_t)((i*2654435761u) >> 13);
            return v;
        };
        for(uint64_t bits : {8, 16, 32, 64})
            for(bool bigEndian : {false, true})
                for(const char* comp : {"none", "lzw", "zstd"})
                    for(uint64_t tile : {0, 16}){
                        total++;
                        const std::string label = "append-" + std::to_string(bits) + (bigEndian ? "-be" : "") + (tile ? "-tiles" : "");
                        step(label.c_str(), comp, "to a classic file");
                        const std::vector<uint8_t> all = pixels(5, bits), a(all.begin(), all.begin() + ax*ay*3*(bits/8)), b(all.begin() + a.size(), all.end());
                        // (64 bits: floats in both; the readers refuse slices of different types)
                        const bool made = writePlainTiff(f, a.data(), ax, ay, 3, 1, bits, bigEndian, bits == 64 ? 3 : 0);
                        // (the file's last directory: the one place that changes is its link, 4 bytes)
                        const std::vector<uint8_t> before = readFileBytes(f);
                        const uint8_t r = made ? add(b, 2, bits, comp, tile) : 9;
                        const std::vector<uint8_t> after = readFileBytes(f);
                        bool ok = made && !before.empty();
                        if(bigEndian && bits > 8) ok = ok && r != 0 && after == before;
                        else{
                            uint64_t changed = 0, first = 0, last = 0;
                            for(uint64_t i = 0; i < before.size() && i < after.size(); i++) if(before[i] != after[i]){ if(!changed++) first = i; last = i; }
                            void* back = r ? nullptr : readTiffParallelWrapperNoXYFlip(f.c_str(), {});
                            TiffInfo info;
                            ok = ok && !r && after.size() > before.size() && after[2 + bigEndian] == 42 && changed && last - first < 4
                                 && !getTiffInfo(f.c_str(), info) && info.z == 5 && back && std::memcmp(back, all.data(), all.size()) == 0;
                            free(back);
                        }
                        if(ok) std::printf("PASS  %-16s %-4s  added to a classic file%s\n", label.c_str(), comp, bigEndian && bits > 8 ? " is refused" : "");
                        else { std::printf("FAIL  %-16s %-4s  added to a classic file (returned %d)\n", label.c_str(), comp, (int)r); failures++; }
                    }
        const std::vector<uint8_t> a = pixels(3, 16), b = pixels(2, 16);
        writePlainTiff(f, a.data(), ax, ay, 3, 1, 16);
        const std::vector<uint8_t> plain = readFileBytes(f);
        writeImageJTiff(f, a.data(), ax, ay, 3, 1, 16, false);
        const std::vector<uint8_t> imageJ = readFileBytes(f);
        std::remove(f.c_str());
        writeTiffParallelWrapper(ax, ay, 3, f.c_str(), a.data(), 16, 0, 8, "wc", false, "lzw", 1, 0, 1);
        const std::vector<uint8_t> own = readFileBytes(f);
        // (the last directory of the plain file is 126 bytes with its link at the end, and its slice's data follow)
        std::vector<uint8_t> loop = plain;
        const uint64_t link = loop.size() - ax*ay*2 - 4;
        if(loop.size() > link + 4){ loop[link] = 8; loop[link + 1] = loop[link + 2] = loop[link + 3] = 0; }
        // (the second of its three directories without an ImageLength: that entry, its second, made another ImageWidth.
        // libtiff stops there, so slices added behind it would be found by no reader)
        std::vector<uint8_t> noLength = plain;
        const uint64_t lengthTag = 8 + (plain.size() - 8)/3 + 2 + 12;
        if(noLength.size() > lengthTag) noLength[lengthTag] = 0;
        const std::string text = "not a TIFF file, but some text";
        const struct { const char* name; std::vector<uint8_t> file; const char* says; } refused[] = {
            {"imagej-stack", imageJ, "ImageJ stack of 3 slices"},
            {"cut-short", std::vector<uint8_t>(plain.begin(), plain.end() - 100), "cut short"},
            {"cut-directory", std::vector<uint8_t>(own.begin(), own.end() - own.size()/4), "cut short"},
            {"circle", loop, "circle"},
            {"no-length", noLength, "lacks the image's size"},
            {"text", std::vector<uint8_t>(text.begin(), text.end()), "not a TIFF"},
            {"two-bytes", {'I', 'I'}, "not a TIFF"},
        };
        for(const auto& c : refused){
            total++;
            step(c.name, "none", "append refused");
            uint8_t r = 0;
            const bool made = put(c.file);
            const std::string said = printedBy(dir + "/said.txt", [&]{ r = add(b, 2, 16, "none", 0); });
            bool ok = made && r != 0 && readFileBytes(f) == c.file;
#ifndef _WIN32
            ok = ok && said.find(c.says) != std::string::npos;
#endif
            if(ok) std::printf("PASS  append-%-14s refused, the file as it was\n", c.name);
            else { std::printf("FAIL  append-%-14s (returned %d)\n", c.name, (int)r); failures++; }
        }
        // Three slices of 1024 strips, the second one's data at the end of the file, in order or its strips in the opposite
        // order, which is as sound: the file does not end with the last slice's data, so every directory is checked whole.
        // Cut short by 4 bytes, where it is the second slice's last or first strip that is not whole, the file is refused.
        // Cut exactly where the last slice's data end, it looks like a file that ends as it should: it is refused since
        // the first places of the second slice's strips came in with its directory (with its tables elsewhere in the
        // file it would not be; see AppendFile::check). A strip past the end in the middle of the last slice, or of its
        // SubIFD, is found in any file
        const struct { const char* name; bool backwards; uint32_t cut; bool sub, damaged; } many[] = {
            {"in order", false, 0, false, false},          {"backwards", true, 0, false, false},
            {"in order, cut", false, 4, false, false},     {"backwards, cut", true, 4, false, false},
            {"slice cut off", false, 8*1024, false, false}, {"last damaged", false, 0, false, true},
            {"with a SubIFD", false, 0, true, false},      {"SubIFD damaged", false, 0, true, true},
        };
        for(const auto& c : many){
            total++;
            step("append-1024", c.name, "to three slices");
            const uint32_t mx = 8, my = 1024, dirBytes = 2 + 9*12 + 4 + 8*my, place[3] = {0, 2, 1};
            const uint32_t dataAt = 8 + 3*dirBytes + 12*c.sub, subAt = dataAt + 3*mx*my;
            std::vector<uint8_t> all(mx*my*4), v = {'I', 'I'};
            for(uint64_t i = 0; i < all.size(); i++) all[i] = (uint8_t)((i*2654435761u) >> 13);
            ijPut16(v, 42, false); ijPut32(v, 8, false);
            // (sub: the offset of its SubIFD, or 0)
            auto directory = [&](uint32_t data, bool turned, uint32_t sub, uint32_t next, bool damaged){
                const uint32_t arrays = (uint32_t)v.size() + 2 + (9 + (sub ? 1 : 0))*12 + 4;
                ijPut16(v, sub ? 10 : 9, false);
                const uint32_t entries[9][3] = {{256, 1, mx}, {257, 1, my}, {258, 1, 8}, {259, 1, 1}, {262, 1, 1}, {273, my, arrays},
                                                {277, 1, 1}, {278, 1, 1}, {279, my, arrays + 4*my}};
                for(const auto& e : entries){ ijEntry(v, (uint16_t)e[0], 4, e[1], false); ijPut32(v, e[2], false); }
                if(sub){ ijEntry(v, 330, 4, 1, false); ijPut32(v, sub, false); }
                ijPut32(v, next, false);
                for(uint32_t i = 0; i < my; i++) ijPut32(v, damaged && i == my/2 ? 0x7FFFFFF0u : data + (turned ? my - 1 - i : i)*mx, false);
                for(uint32_t i = 0; i < my; i++) ijPut32(v, mx, false);
            };
            for(uint32_t k = 0; k < 3; k++)
                directory(dataAt + place[k]*mx*my, c.backwards && k == 1, c.sub && k == 2 ? subAt : 0, k < 2 ? 8 + (k + 1)*dirBytes : 0,
                          c.damaged && !c.sub && k == 2);
            for(uint32_t k : {0, 2, 1})
                for(uint32_t i = 0; i < my; i++){
                    const uint8_t* row = &all[(k*my + (c.backwards && k == 1 ? my - 1 - i : i))*mx];
                    v.insert(v.end(), row, row + mx);
                }
            if(c.sub) directory(dataAt, false, 0, 0, c.damaged);
            v.resize(v.size() - c.cut);
            const bool refuse = c.cut || c.damaged, made = put(v);
            const uint8_t r = writeTiffParallelWrapper(mx, my, 1, f.c_str(), &all[3*mx*my], 8, 0, 1, "a", false, "none", 1, 0, 1);
            void* back = r ? nullptr : readTiffParallelWrapperNoXYFlip(f.c_str(), {});
            const bool ok = made && (refuse ? r != 0 && readFileBytes(f) == v : back && std::memcmp(back, all.data(), all.size()) == 0);
            free(back);
            if(ok) std::printf("PASS  append-1024      %-15s %s\n", c.name, refuse ? "refused, the file as it was" : "added");
            else { std::printf("FAIL  append-1024      %-15s (returned %d)\n", c.name, (int)r); failures++; }
        }
        // An uncompressed strip or tile is as long as its rows need, whatever its byte count says. Three slices of one kind, the
        // second one's data at the end of the file. Cut short with byte counts that are too small, the file is refused: a
        // reader says that it ends too early, and would take the new slice's bytes for the missing ones. Whole, with byte
        // counts far past the end, it is added to. lzw: marked as compressed, where the byte count is what there is.
        // Reading such old slices whole goes by the rows on Linux only (see wrongCountsRead); the new slice reads everywhere.
        const struct { const char* name; uint32_t w, h, bits, spp, rps, tile; int comp; bool planar; uint32_t across, down, slice; } kinds[] = {
            {"one strip", 40, 24, 16, 1, 24, 0, 1, false, 0, 0, 1920},     {"no tag 259", 40, 24, 16, 1, 24, 0, 0, false, 0, 0, 1920},
            {"short last", 40, 10, 16, 1, 4, 0, 1, false, 0, 0, 800},      {"rps 2^32-1", 40, 24, 8, 1, 0xFFFFFFFFu, 0, 1, false, 0, 0, 960},
            {"tiles", 20, 20, 8, 1, 0, 16, 1, false, 0, 0, 1024},          {"rgb", 20, 10, 8, 3, 4, 0, 1, false, 0, 0, 600},
            {"planar", 20, 10, 8, 3, 4, 0, 1, true, 0, 0, 600},            {"planar tiles", 20, 20, 8, 3, 0, 16, 1, true, 0, 0, 3072},
            {"12 bits", 5, 10, 12, 1, 4, 0, 1, false, 0, 0, 80},           {"1 bit", 21, 9, 1, 1, 4, 0, 1, false, 0, 0, 27},
            {"ycbcr 2x2", 21, 9, 8, 3, 4, 0, 1, false, 2, 2, 330},         {"width twice", 40, 24, 16, 1, 24, 0, 1, false, 0, 0, 1920},
            {"huge", 40, 24, 16, 1, 24, 0, 1, false, 0, 0, 1920},          {"lzw", 40, 24, 16, 1, 24, 0, 5, false, 0, 0, 1920},
        };
        enum { Right, CountsLarge, CountsSmall, CutCountsRight, CutCountsSmall, Damages };
        const char* damages[Damages] = {"whole", "whole, counts large", "whole, counts small", "cut", "cut, counts small"};
        for(const auto& c : kinds)
            for(int damage = 0; damage < Damages; damage++){
                const std::string name = c.name;
                total++;
                step("append-needed", c.name, damages[damage]);
                // (the bytes of each strip or tile of a slice)
                std::vector<uint32_t> sizes;
                const uint32_t planes = c.planar ? c.spp : 1, samples = c.planar ? 1 : c.spp;
                for(uint32_t p = 0; p < planes; p++){
                    if(c.tile) for(uint32_t t = 0; t < ((c.w + c.tile - 1)/c.tile)*((c.h + c.tile - 1)/c.tile); t++) sizes.push_back(c.tile*c.tile*samples*c.bits/8);
                    else for(uint32_t r = 0; r < c.h; r += std::min(c.rps, c.h)){
                        const uint32_t rows = std::min(std::min(c.rps, c.h), c.h - r);
                        sizes.push_back(c.across ? (rows + c.down - 1)/c.down*((c.w + c.across - 1)/c.across*(c.across*c.down + 2)) : rows*((c.w*samples*c.bits + 7)/8));
                    }
                }
                const uint32_t n = (uint32_t)sizes.size(), place[3] = {0, 2, 1};
                uint32_t slice = 0;
                for(uint32_t q : sizes) slice += q;
                std::vector<uint8_t> v = {'I', 'I'}, all((size_t)slice*3);
                for(uint64_t i = 0; i < all.size(); i++) all[i] = (uint8_t)((i*2654435761u) >> 13);
                ijPut16(v, 42, false); ijPut32(v, 8, false);
                uint32_t dirBytes = 0;
                for(int pass = 0; pass < 2; pass++){   // (the first for the directory's length)
                    v.resize(8);
                    for(uint32_t k = 0; k < 3; k++){
                        struct E { uint32_t tag, type, count, value; };
                        std::vector<E> e = {{256, 4, 1, c.w}, {257, 4, 1, name == "huge" && k == 1 ? 0xFFFFFFFEu : c.h}, {258, 3, c.spp, c.bits}};
                        if(name == "width twice") e.insert(e.begin() + 1, {256, 4, 1, 1});   // (libtiff takes the first)
                        if(c.comp) e.push_back({259, 3, 1, (uint32_t)c.comp});
                        e.push_back({262, 3, 1, c.across ? 6u : 1u});
                        if(!c.tile) e.push_back({273, 4, n, 0});
                        e.push_back({277, 3, 1, c.spp});
                        if(!c.tile){ e.push_back({278, 4, 1, name == "huge" && k == 1 ? 0xFFFFFFFEu : c.rps}); e.push_back({279, 4, n, 0}); }
                        e.push_back({284, 3, 1, c.planar ? 2u : 1u});
                        if(c.tile) for(const E& t : {E{322, 4, 1, c.tile}, E{323, 4, 1, c.tile}, E{324, 4, n, 0}, E{325, 4, n, 0}}) e.push_back(t);
                        if(c.across) e.push_back({530, 3, 2, c.across | c.down << 16});
                        const uint32_t start = (uint32_t)v.size(), arrays = start + 2 + (uint32_t)e.size()*12 + 4;
                        std::vector<uint8_t> tail;
                        ijPut16(v, (uint16_t)e.size(), false);
                        for(const E& t : e){
                            const bool offsets = t.tag == 273 || t.tag == 324, counts = t.tag == 279 || t.tag == 325;
                            std::vector<uint8_t> x;
                            if(offsets){
                                uint32_t at = 8 + 3*dirBytes + place[k]*slice;
                                for(uint32_t q : sizes){ ijPut32(x, at, false); at += q; }
                            }
                            else if(counts) for(uint32_t q : sizes) ijPut32(x, damage == CountsLarge ? 100000000 + q : damage == CountsSmall || damage == CutCountsSmall ? q/2 : q, false);
                            else if(t.tag == 258) for(uint32_t q = 0; q < c.spp; q++) ijPut16(x, (uint16_t)c.bits, false);
                            else ijPut32(x, t.value, false);
                            ijEntry(v, (uint16_t)t.tag, (uint16_t)t.type, t.count, false);
                            if(x.size() <= 4){ x.resize(4); v.insert(v.end(), x.begin(), x.end()); }
                            else{ ijPut32(v, arrays + (uint32_t)tail.size(), false); tail.insert(tail.end(), x.begin(), x.end()); }
                        }
                        ijPut32(v, k < 2 ? 8 + (k + 1)*dirBytes : 0, false);
                        v.insert(v.end(), tail.begin(), tail.end());
                        dirBytes = (uint32_t)v.size() - start;
                    }
                }
                for(uint32_t k : {0, 2, 1}) v.insert(v.end(), all.begin() + (long)(k*slice), all.begin() + (long)((k + 1)*slice));
                const bool cut = damage == CutCountsRight || damage == CutCountsSmall;
                if(cut) v.pop_back();
                const bool refuse = name == "huge" || (c.comp == 5 ? damage == CountsLarge || damage == CutCountsRight : cut), made = put(v) && slice == c.slice;
                const std::vector<uint8_t> more(c.w*c.h*2, 7);
                const uint8_t r = writeTiffParallelWrapper(c.w, c.h, 1, f.c_str(), more.data(), c.bits == 16 ? 16 : 8, 0, 4, "a", false, "none", 1, 0, 1);
                const std::vector<uint8_t> after = readFileBytes(f);
                const size_t link = 8 + 3*(size_t)dirBytes;   // (somewhere before it, in the last directory)
                bool ok = made && (refuse ? r != 0 && after == v : !r && after.size() > v.size() && std::equal(v.begin() + (long)link, v.end(), after.begin() + (long)link));
                // (gray whole samples: the old slices and the new one read right)
                if(ok && !refuse && c.spp == 1 && c.bits % 8 == 0 && c.comp != 5 && !c.tile){
                    void* back = readTiffParallelWrapperNoXYFlip(f.c_str(), {});
                    ok = back ? !std::memcmp(back, all.data(), all.size()) && !std::memcmp(static_cast<uint8_t*>(back) + all.size(), more.data(), slice)
                              : !wrongCountsRead && n > 1 && damage != Right;
                    free(back);
                    back = readTiffParallelWrapperNoXYFlip(f.c_str(), {3, 4});
                    ok = ok && back && !std::memcmp(back, more.data(), slice);
                    free(back);
                }
                if(ok) std::printf("PASS  append-needed    %-13s %-20s %s\n", c.name, damages[damage], refuse ? "refused, the file as it was" : "added");
                else { std::printf("FAIL  append-needed    %-13s %-20s (returned %d, %u bytes a slice)\n", c.name, damages[damage], (int)r, slice); failures++; }
            }
        // The link of the last directory is what an append changes. Where that directory's number of entries is damaged, the link
        // lies in the slice's own data (uncompressed, or as long as its byte count says) or in its tables, and the file is
        // refused: the slice would change without a word. Numbers of a signed type, which libtiff takes, are checked as others.
        for(const char* how : {"in a strip", "in a compressed strip", "in the tables", "signed", "signed, cut"}){
            total++;
            step("append-link", how, "to a classic file");
            const std::string name = how;
            std::vector<uint8_t> v = plain;
            const uint64_t page = (plain.size() - 8)/3, last = 8 + 2*page, entries = (page - ax*ay*2 - 6)/12;
            const bool sign = name.compare(0, 6, "signed") == 0;
            if(sign) for(uint64_t k = 0; k < 3; k++) for(uint64_t i = 0; i < entries; i++){ uint8_t& type = v[8 + k*page + 2 + i*12 + 2]; type = type == 3 ? 8 : type == 4 ? 9 : type; }
            if(name == "signed, cut") v.resize(v.size() - 100);
            if(name == "in a strip" || name == "in a compressed strip"){   // (the slice's data, all 0, right behind the directory)
                std::fill(v.end() - (long)(ax*ay*2), v.end(), (uint8_t)0);
                v[last] = (uint8_t)(entries + 5);
                if(name != "in a strip") for(uint64_t i = 0; i < entries; i++) if(v[last + 2 + i*12] == 3 && v[last + 3 + i*12] == 1) v[last + 2 + i*12 + 8] = 5;
            }
            if(name == "in the tables"){   // (one slice of three strips that were never written: their places are 0)
                v = {'I', 'I'};
                ijPut16(v, 42, false); ijPut32(v, 8, false); ijPut16(v, 10, false);   // (9 entries are there)
                const uint32_t tables = 8 + 2 + 9*12 + 4, e[9][3] = {{256, 1, 40}, {257, 1, 24}, {258, 1, 16}, {259, 1, 1}, {262, 1, 1}, {273, 3, tables}, {277, 1, 1}, {278, 1, 8}, {279, 3, tables + 12}};
                for(const auto& q : e){ ijEntry(v, (uint16_t)q[0], 4, q[1], false); ijPut32(v, q[2], false); }
                v.resize(v.size() + 4 + 6*4 + 100);
            }
            const bool refuse = name != "signed", made = put(v) && (entries == 9 || entries == 10);
            const uint8_t r = add(b, 2, 16, "none", 0);
            std::vector<uint8_t> all = a;
            all.insert(all.end(), b.begin(), b.end());
            void* back = r ? nullptr : readTiffParallelWrapperNoXYFlip(f.c_str(), {});
            const bool ok = made && (refuse ? r != 0 && readFileBytes(f) == v : back && !std::memcmp(back, all.data(), all.size()));
            free(back);
            if(ok) std::printf("PASS  append-link      %-22s %s\n", how, refuse ? "refused, the file as it was" : "added");
            else { std::printf("FAIL  append-link      %-22s (returned %d)\n", how, (int)r); failures++; }
        }
        // Sound files, their parts in each order that programs write, where the link touches a strip or a table, or lies between
        // two: slices are added, twice, and all are right. (S: a slice's strips, D: its directory, T: its tables)
        const struct { const char* name; const char* order; uint32_t z, large; } layouts[] = {
            {"tifffile", "DTS", 3, 0},                {"tifffile, one strip", "DS", 3, 0},     {"libtiff, imwrite", "SDT", 3, 0},
            {"imwrite, one strip", "SD", 3, 0},       {"tables first", "TDS", 3, 0},           {"between strips", "sDTS", 3, 0},
            {"ImageJ, one slice", "DTS", 1, 0},       {"counts too large", "SDT", 3, 60},      {"counts too large, one strip", "SD", 3, 60},
        };
        for(const auto& c : layouts){
            total++;
            step("append-layout", c.name, "twice");
            const std::string order = c.order;
            const uint32_t n = order.find('T') == std::string::npos ? 1 : 3, dirBytes = 2 + 9*12 + 4, tableBytes = n > 1 ? 8*n : 0, strip = (uint32_t)(ax*ay*2)/n;
            const uint32_t page = dirBytes + tableBytes + n*strip;
            std::vector<uint8_t> v = {'I', 'I'}, all(a.begin(), a.begin() + (long)(ax*ay*2*c.z));
            ijPut16(v, 42, false);
            for(uint32_t k = 0; k < c.z; k++){
                // (s: the first strip, S: the others)
                const uint32_t start = 8 + k*page;
                uint32_t at = start, dir = 0, table = 0, place[3] = {0, 0, 0};
                const bool split = order[0] == 's';
                for(char p : order){
                    if(p == 'D'){ dir = at; at += dirBytes; }
                    if(p == 'T'){ table = at; at += tableBytes; }
                    if(p == 's'){ place[0] = at; at += strip; }
                    if(p == 'S') for(uint32_t i = split ? 1 : 0; i < n; i++){ place[i] = at; at += strip; }
                }
                if(!k) ijPut32(v, dir, false);
                for(char p : order){
                    if(p == 'D'){
                        ijPut16(v, 9, false);
                        const uint32_t e[9][3] = {{256, 1, (uint32_t)ax}, {257, 1, (uint32_t)ay}, {258, 1, 16}, {259, 1, 1}, {262, 1, 1}, {273, n, n > 1 ? table : place[0]},
                                                  {277, 1, 1}, {278, 1, (uint32_t)ay/n}, {279, n, n > 1 ? table + 4*n : strip + c.large}};
                        for(const auto& q : e){ ijEntry(v, (uint16_t)q[0], 4, q[1], false); ijPut32(v, q[2], false); }
                        ijPut32(v, k + 1 < c.z ? dir + page : 0, false);
                    }
                    if(p == 'T'){ for(uint32_t i = 0; i < n; i++) ijPut32(v, place[i], false); for(uint32_t i = 0; i < n; i++) ijPut32(v, strip + c.large, false); }
                    const auto from = all.begin() + (long)(k*n*strip);
                    if(p == 's') v.insert(v.end(), from, from + (long)strip);
                    if(p == 'S') v.insert(v.end(), from + (long)(split ? strip : 0), from + (long)(n*strip));
                }
            }
            bool ok = put(v);
            for(int twice = 0; twice < 2; twice++){
                ok = ok && !add(b, 2, 16, "none", 0);
                all.insert(all.end(), b.begin(), b.end());
                void* back = ok ? readTiffParallelWrapperNoXYFlip(f.c_str(), {}) : nullptr;
                ok = back && !std::memcmp(back, all.data(), all.size());
                free(back);
            }
            if(ok) std::printf("PASS  append-layout    %s\n", c.name);
            else { std::printf("FAIL  append-layout    %s\n", c.name); failures++; }
        }
        // Slices of one strip without StripByteCounts (libtiff works the count out from the size): slices are added as to any
        // other file. With counts of a type that is no whole number no reader opens the file, before or after: the call
        // returns, and of the old file only the last link may change
        for(const char* how : {"without", "as floats"}){
            total++;
            step("append-no-counts", how, "to three slices");
            std::vector<uint8_t> v = plain;
            const uint64_t page = (plain.size() - 8)/3;
            for(uint64_t k = 0; k < 3; k++){
                uint8_t* e = &v[8 + k*page + 2 + 8*12];   // (the ninth entry, 279: made a private tag, or of type 11)
                if(how[0] == 'w'){ e[0] = 0xF1; e[1] = 0xFF; std::memmove(e, e + 12, 12); e[12] = 0xF1; e[13] = 0xFF; }
                else e[2] = 11;
            }
            const bool made = put(v);
            const uint8_t r = add(b, 2, 16, "none", 0);
            std::vector<uint8_t> all = a;
            all.insert(all.end(), b.begin(), b.end());
            void* back = r ? nullptr : readTiffParallelWrapperNoXYFlip(f.c_str(), {});
            bool ok = made && back && std::memcmp(back, all.data(), all.size()) == 0;
            if(how[0] == 'a'){
                const std::vector<uint8_t> after = readFileBytes(f);
                ok = made && after.size() >= v.size() && std::equal(v.begin(), v.begin() + (long)link, after.begin())
                     && std::equal(v.begin() + (long)link + 4, v.end(), after.begin() + (long)link + 4);
            }
            if(ok) std::printf("PASS  append-no-counts %s\n", how);
            else { std::printf("FAIL  append-no-counts %s (returned %d)\n", how, (int)r); failures++; }
            free(back);
        }
        // An empty file, and one with a header only, become TIFFs of the new slices
        const uint8_t classicHead[8] = {'I', 'I', 42, 0, 0, 0, 0, 0};
        for(int head : {0, 8}){
            total++;
            put(std::vector<uint8_t>(classicHead, classicHead + head));
            const uint8_t r = add(b, 2, 16, "lzw", 0);
            void* back = r ? nullptr : readTiffParallelWrapperNoXYFlip(f.c_str(), {});
            const std::vector<uint8_t> after = readFileBytes(f);
            if(back && std::memcmp(back, b.data(), b.size()) == 0 && after[2] == (head ? 42 : 43)) std::printf("PASS  append-to-%d-bytes\n", head);
            else { std::printf("FAIL  append-to-%d-bytes (returned %d)\n", head, (int)r); failures++; }
            free(back);
        }
#ifndef _WIN32
        // Near 4 GB, the file sparse: its one directory first, its slice's data at its end
        for(int64_t below : {100, 60000, 300000})
            for(const char* comp : {"none", "lzw"}){
                total++;
                step("append-4GB", comp, "near the limit");
                const uint64_t sliceBytes = ax*ay*2, end = 0xFFFFFFFFull - (uint64_t)below, more = 60;
                std::mt19937 gen(5);
                std::vector<uint8_t> noise(sliceBytes*more);
                for(uint8_t& v : noise) v = (uint8_t)gen();
                writePlainTiff(f, a.data(), ax, ay, 1, 1, 16);
                std::vector<uint8_t> one = readFileBytes(f);
                one.resize(one.size() - sliceBytes);
                const uint32_t at = (uint32_t)(end - sliceBytes);
                for(int k = 0; k < 4; k++) one[8 + 2 + 5*12 + 8 + k] = (uint8_t)(at >> 8*k);   // (its 6th entry: StripOffsets)
                put(one);
                const int fd = ::open(f.c_str(), O_RDWR);
                const bool made = fd >= 0 && pwrite(fd, a.data(), sliceBytes, (off_t)at) == (ssize_t)sliceBytes;
                if(fd >= 0) ::close(fd);
                uint8_t r = 0;
                const std::string said = printedBy(dir + "/said.txt", [&]{ r = add(noise, more, 16, comp, 0); });
                struct stat st;
                const bool fits = below == 300000;   // (115 KB of data, and as LZW more)
                void* back = readTiffParallelWrapperNoXYFlip(f.c_str(), {});
                TiffInfo info;
                bool ok = made && stat(f.c_str(), &st) == 0 && (fits ? !r && st.st_size > (off_t)end && st.st_size <= (off_t)0xFFFFFFFF : r && st.st_size == (off_t)end)
                          && !getTiffInfo(f.c_str(), info) && info.z == (fits ? more + 1 : 1) && back && std::memcmp(back, a.data(), sliceBytes) == 0
                          && (!fits || std::memcmp((uint8_t*)back + sliceBytes, noise.data(), noise.size()) == 0)
                          && (fits || said.find("4 GB") != std::string::npos);
                free(back);
                if(ok) std::printf("PASS  append-4GB       %-4s  %lld bytes below: %s\n", comp, (long long)below, fits ? "added" : "refused, the file as it was");
                else { std::printf("FAIL  append-4GB       %-4s  %lld bytes below (returned %d)\n", comp, (long long)below, (int)r); failures++; }
            }
        // A disk that fills up midway
        {
            struct rlimit oldLimit;
            getrlimit(RLIMIT_FSIZE, &oldLimit);
            void (*oldHandler)(int) = std::signal(SIGXFSZ, SIG_IGN);
            const std::vector<uint8_t> many = pixels(400, 16);
            for(const std::vector<uint8_t>* start : {&plain, &own})
                for(const char* comp : {"none", "lzw"})
                    for(double frac : {0.01, 0.5, 0.9}){
                        total++;
                        step("append-full", comp, start == &plain ? "classic" : "own");
                        put(*start);
                        struct rlimit lim = oldLimit;
                        lim.rlim_cur = (rlim_t)(start->size() + many.size()*frac);
                        setrlimit(RLIMIT_FSIZE, &lim);
                        const uint8_t r = add(many, 400, 16, comp, 0);
                        setrlimit(RLIMIT_FSIZE, &oldLimit);
                        if(r && readFileBytes(f) == *start) std::printf("PASS  append-full      %-4s  the file as it was\n", comp);
                        else { std::printf("FAIL  append-full      %-4s  at %.2f (returned %d)\n", comp, frac, (int)r); failures++; }
                    }
            std::signal(SIGXFSZ, oldHandler);
        }
#endif
        std::remove(f.c_str());
    }

    // ---- Slices of so many strips that their offsets and byte counts take 64 KB or more, uncompressed: they are written
    // from libtiff's own memory, which is freed at once, and waited in the writer's queue by its address, so that a "wc"
    // or "a" write reported success and its file could not be read
    {
        const uint64_t sx = 16, sy = 40000, sz = 3;
        std::vector<uint8_t> src(sx*sy*(sz + 1));
        for(uint64_t i = 0; i < src.size(); i++) src[i] = (uint8_t)((i*2654435761u) >> 11);
        const std::string f = dir + "/many-strips.tif";
        for(const char* mode : {"w", "wc", "a"})
            for(int classic : {0, 1}){
                if(classic && std::strcmp(mode, "a")) continue;
                total++;
                step("many-strips", mode, "write and read");
                // ("a": three slices added to one, of a BigTIFF or of a classic TIFF)
                const bool add = !std::strcmp(mode, "a");
                bool ok = !add || (classic ? writePlainTiff(f, src.data(), sx, sy, 1, 1, 8)
                                           : !writeTiffParallelWrapper(sx, sy, 1, f.c_str(), src.data(), 8, 0, 0, "wc", false, "lzw", 1, 0, 1));
                ok = ok && !writeTiffParallelWrapper(sx, sy, sz, f.c_str(), src.data() + (add ? sx*sy : 0), 8, 0, 1, mode, false, "none", 1, 0, 1);
                void* back = ok ? readTiffParallelWrapperNoXYFlip(f.c_str(), {}) : nullptr;
                TiffInfo info;
                ok = back && !getTiffInfo(f.c_str(), info) && info.z == sz + add && std::memcmp(back, src.data(), sx*sy*(sz + add)) == 0;
                free(back);
                std::remove(f.c_str());
                if(ok) std::printf("PASS  many-strips      mode %s%s\n", mode, classic ? ", to a classic file" : "");
                else { std::printf("FAIL  many-strips      mode %s%s\n", mode, classic ? ", to a classic file" : ""); failures++; }
            }
    }

    // ---- Numbers past the 32 bits TIFF has for them: rows per strip are the whole image, and images and tiles of such
    // sizes are refused before a file is made (they were cut to 32 bits: files that read back wrong, and a crash)
    {
        const std::string f = dir + "/past-32-bits.tif";
        const uint64_t two32 = (uint64_t)1 << 32;
        std::vector<uint16_t> src(30*40*2);
        for(uint64_t i = 0; i < src.size(); i++) src[i] = (uint16_t)(i*31 + 7);
        for(const char* mode : {"w", "wc"})
            for(uint64_t rows : {two32 - 1, two32, two32 + 5, ~(uint64_t)0}){
                total++;
                step("rows-per-strip", mode, "past 32 bits");
                const uint8_t r = writeTiffParallelWrapper(30, 40, 2, f.c_str(), src.data(), 16, 0, rows, mode, false, "lzw", 1, 0, 1);
                void* back = r ? nullptr : readTiffParallelWrapperNoXYFlip(f.c_str(), {});
                if(back && std::memcmp(back, src.data(), src.size()*2) == 0) std::printf("PASS  rows-per-strip   %llu, mode %s\n", (unsigned long long)rows, mode);
                else { std::printf("FAIL  rows-per-strip   %llu, mode %s (returned %d)\n", (unsigned long long)rows, mode, (int)r); failures++; }
                free(back);
                std::remove(f.c_str());
            }
        // (refused from the numbers alone: the data are never read)
        const struct { const char* name; uint64_t x, y, tile; } sizes[] = {
            {"tile of 2^32", 30, 40, two32}, {"tile of 2^32 + 16", 30, 40, two32 + 16}, {"tile of 2^60", 30, 40, (uint64_t)1 << 60},
            {"width of 2^32", two32, 1, 0}, {"height of 2^32 + 1", 1, two32 + 1, 0},
        };
        for(const auto& c : sizes){
            total++;
            step("past-32-bits", c.name, "refused");
            const uint8_t r = writeTiffParallelWrapper(c.x, c.y, 1, f.c_str(), src.data(), 16, 0, 0, "w", false, "none", 1, c.tile, 1);
            FILE* there = std::fopen(f.c_str(), "rb");
            if(there) std::fclose(there);
            if(r && !there) std::printf("PASS  past-32-bits     %s refused\n", c.name);
            else { std::printf("FAIL  past-32-bits     %s (returned %d)\n", c.name, (int)r); failures++; }
            std::remove(f.c_str());
        }
    }

    // ---- Directories unlike the first. The readers plan a read from the first
    // directory, and a directory laid out otherwise read wrong data with no
    // error (more rows per strip in the first, planar after chunky) or failed
    // (tiles after strips, tiles of another size); one of another size or
    // pixel read as garbage or overflowed the scanline fallback. Now one laid
    // out otherwise reads right, by its own layout, and one that does not fit
    // fails the read, writing nothing past the output: whole stacks and slice
    // ranges, in both layouts, with 1 thread and 8, stacks of a few large
    // slices (read slice by slice, or in pieces) included, and the scanline
    // fallbacks called directly.
    {
        struct MX { const char* name; std::vector<MixedDir> dirs; bool fits; };
        const MixedDir g16{40, 24, 16, 1, 8, 0, COMPRESSION_LZW, false};
        auto with = [](MixedDir d, std::function<void(MixedDir&)> f){ f(d); return d; };
        const std::vector<MX> mxCases = {
            {"mx-rps-larger",    {with(g16, [](MixedDir& d){ d.rps = 24; }), g16, g16}, true},
            {"mx-rps-smaller",   {g16, with(g16, [](MixedDir& d){ d.rps = 24; }), with(g16, [](MixedDir& d){ d.rps = 3; })}, true},
            {"mx-rps-none",      {with(g16, [](MixedDir& d){ d.rps = 24; d.comp = COMPRESSION_NONE; }), with(g16, [](MixedDir& d){ d.comp = COMPRESSION_NONE; }),
                                  with(g16, [](MixedDir& d){ d.rps = 1; d.comp = COMPRESSION_NONE; })}, true},
            {"mx-codecs",        {g16, with(g16, [](MixedDir& d){ d.comp = COMPRESSION_NONE; }), with(g16, [](MixedDir& d){ d.comp = COMPRESSION_ZSTD; })}, true},
            {"mx-codecs-none",   {with(g16, [](MixedDir& d){ d.comp = COMPRESSION_NONE; }), g16, with(g16, [](MixedDir& d){ d.comp = COMPRESSION_ZSTD; })}, true},
            {"mx-tiles-strips",  {g16, with(g16, [](MixedDir& d){ d.tile = 16; }), g16}, true},
            {"mx-strips-tiles",  {with(g16, [](MixedDir& d){ d.tile = 16; }), g16, with(g16, [](MixedDir& d){ d.tile = 32; })}, true},
            {"mx-planar",        {with(g16, [](MixedDir& d){ d.spp = 3; }), with(g16, [](MixedDir& d){ d.spp = 3; d.planar = true; }),
                                  with(g16, [](MixedDir& d){ d.spp = 3; d.planar = true; d.tile = 16; })}, true},
            {"mx-chunky",        {with(g16, [](MixedDir& d){ d.spp = 3; d.planar = true; }), with(g16, [](MixedDir& d){ d.spp = 3; d.rps = 5; }),
                                  with(g16, [](MixedDir& d){ d.spp = 3; d.planar = true; d.rps = 24; })}, true},
            {"mx-planar-strips", {with(g16, [](MixedDir& d){ d.spp = 3; }), with(g16, [](MixedDir& d){ d.spp = 3; d.planar = true; }),
                                  with(g16, [](MixedDir& d){ d.spp = 3; })}, true},
            {"mx-chunky-strips", {with(g16, [](MixedDir& d){ d.spp = 3; d.planar = true; }), with(g16, [](MixedDir& d){ d.spp = 3; d.planar = true; }),
                                  with(g16, [](MixedDir& d){ d.spp = 3; })}, true},
            {"mx-pieces",        {MixedDir{1024, 1024, 16, 1, 64, 0, COMPRESSION_LZW, false}, MixedDir{1024, 1024, 16, 1, 16, 0, COMPRESSION_LZW, false},
                                  MixedDir{1024, 1024, 16, 1, 64, 0, COMPRESSION_ZSTD, false}}, true},
            {"mx-slice-by-slice",{MixedDir{1024, 1024, 32, 1, 64, 0, COMPRESSION_LZW, false}, MixedDir{1024, 1024, 32, 1, 16, 0, COMPRESSION_LZW, false}}, true},
            // (a later page without the SampleFormat tag is of the first page's type)
            {"mx-float-untagged",{with(g16, [](MixedDir& d){ d.format = SAMPLEFORMAT_IEEEFP; }), g16, g16}, true},
            {"mx-uint-untagged", {with(g16, [](MixedDir& d){ d.format = SAMPLEFORMAT_UINT; }), g16, g16}, true},
            {"mx-untagged-uint", {g16, with(g16, [](MixedDir& d){ d.format = SAMPLEFORMAT_UINT; }), g16}, true},
            {"mx-untagged-float",{g16, with(g16, [](MixedDir& d){ d.format = SAMPLEFORMAT_IEEEFP; }), g16}, false},
            {"mx-smaller",       {g16, with(g16, [](MixedDir& d){ d.x = 20; d.y = 12; }), g16}, false},
            {"mx-larger",        {g16, with(g16, [](MixedDir& d){ d.x = 80; d.y = 48; }), g16}, false},
            {"mx-larger-raw",    {with(g16, [](MixedDir& d){ d.comp = COMPRESSION_NONE; d.rps = 4; }),
                                  with(g16, [](MixedDir& d){ d.comp = COMPRESSION_NONE; d.x = 80; d.y = 48; d.rps = 48; }),
                                  with(g16, [](MixedDir& d){ d.comp = COMPRESSION_NONE; })}, false},
            {"mx-bits",          {g16, with(g16, [](MixedDir& d){ d.bits = 32; }), g16}, false},
            {"mx-samples",       {g16, with(g16, [](MixedDir& d){ d.spp = 3; }), g16}, false},
        };
        const int prevThreads = omp_get_max_threads();
        for(const MX& c : mxCases){
            total++;
            const MixedDir& d0 = c.dirs[0];
            const uint64_t es = d0.bits/8, sliceBytes = (uint64_t)d0.x*d0.y*d0.spp*es, z = c.dirs.size();
            std::vector<std::vector<uint8_t>> data;
            uint64_t st = 0x51AF0DD5EEDull ^ (uint64_t)std::strlen(c.name);
            for(const MixedDir& d : c.dirs){
                data.emplace_back((uint64_t)d.x*d.y*d.spp*(d.bits/8));
                for(uint8_t& b : data.back()){ st = st*6364136223846793005ull + 1442695040888963407ull; b = (uint8_t)(st >> 59); }
            }
            // What the read of the slices that fit returns (dir 1 is the odd one out of those that do not)
            std::vector<uint8_t> src, flip;
            for(uint64_t k = 0; k < z; k++) src.insert(src.end(), data[k].begin(), data[k].end());
            if(c.fits) flip = flipped(src.data(), d0.x, d0.y, z, d0.spp, es);
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "mixed dirs", "write fixture");
            const bool made = writeMixedTiff(path, c.dirs, data);
            TiffInfo info;
            std::string bad = made && !getTiffInfo(path.c_str(), info) && info.z == z ? "" : " fixture";
            std::vector<std::vector<uint64_t>> ranges = {{}, {1}, {1, z}, {z - 1}};
            for(int t : {1, 8})
                for(const std::vector<uint64_t>& r : ranges)
                    for(uint8_t fl = 0; fl < 2 && bad.empty(); fl++){
                        omp_set_num_threads(t);
                        const uint64_t first = r.empty() ? 0 : r[0], count = r.empty() ? z : r.size() == 2 ? r[1] - r[0] : 1;
                        // (the odd directory of those that do not fit is 1; a read without it reads right)
                        const bool shouldRead = c.fits || first > 1 || first + count <= 1;
                        std::vector<uint8_t> out(sliceBytes*count + 4096, 0xA5);
                        step(c.name, "mixed dirs", "read");
                        const bool read = readTiffParallelInfo(path.c_str(), info, out.data(), fl, r) != NULL;
                        bool good = read == shouldRead && std::all_of(out.begin() + sliceBytes*count, out.end(), [](uint8_t v){ return v == 0xA5; });
                        if(good && read){
                            if(c.fits) good = std::memcmp(out.data(), (fl ? flip : src).data() + first*sliceBytes, sliceBytes*count) == 0;
                            else{
                                const std::vector<uint8_t> f = flipped(data[first].data(), d0.x, d0.y, 1, d0.spp, es);
                                good = count == 1 && std::memcmp(out.data(), (fl ? f : data[first]).data(), sliceBytes) == 0;
                            }
                        }
                        if(!good) bad += std::string(" ") + (fl ? "flip" : "C") + "/" + (r.empty() ? "all" : r.size() == 2 ? "range" : "slice")
                                         + std::to_string(first) + "/" + std::to_string(t) + "t";
                    }
            // The per-slice form, and the scanline fallbacks, of the whole stack
            if(bad.empty()){
                omp_set_num_threads(prevThreads);
                step(c.name, "mixed dirs", "per-slice read and fallbacks");
                std::vector<std::vector<uint8_t>> bufs(z, std::vector<uint8_t>(sliceBytes + 64, 0xA5));
                std::vector<void*> table;
                for(auto& b : bufs) table.push_back(b.data());
                bool good = readTiffParallelInfo(path.c_str(), info, table, 0, {}) == c.fits;
                for(uint64_t k = 0; k < z && good; k++)
                    good = std::all_of(bufs[k].begin() + sliceBytes, bufs[k].end(), [](uint8_t v){ return v == 0xA5; })
                           && (!c.fits || std::memcmp(bufs[k].data(), data[k].data(), sliceBytes) == 0);
                for(uint8_t fl = 0; fl < 2 && good; fl++){
                    std::vector<uint8_t> out(sliceBytes*z + 4096, 0xA5);
                    const bool read = !readTiffParallelBak(d0.x, d0.y, z, path.c_str(), out.data(), d0.bits, 0, fl);
                    good = read == c.fits && std::all_of(out.begin() + sliceBytes*z, out.end(), [](uint8_t v){ return v == 0xA5; })
                           && (!c.fits || std::memcmp(out.data(), (fl ? flip : src).data(), sliceBytes*z) == 0);
                    // (the single-image fallback, of the odd directory)
                    std::vector<uint8_t> one(sliceBytes + 4096, 0xA5);
                    const bool read1 = !readTiffParallel2DBak(d0.x, d0.y, 1, path.c_str(), one.data(), d0.bits, 1, fl);
                    const bool strips1 = c.dirs[1].tile == 0;
                    good = good && std::all_of(one.begin() + sliceBytes, one.end(), [](uint8_t v){ return v == 0xA5; })
                           && (c.fits && strips1 ? read1 && std::memcmp(one.data(), (fl ? flip : src).data() + sliceBytes, sliceBytes) == 0 : !c.fits ? !read1 : true);
                }
                if(!good) bad += " per-slice/fallbacks";
            }
            omp_set_num_threads(prevThreads);
            std::remove(path.c_str());
            if(bad.empty()) std::printf("PASS  %-18s mixed directories\n", c.name);
            else { std::printf("FAIL  %-18s mixed directories (%s)\n", c.name, bad.c_str() + 1); failures++; }
        }
    }

    // ---- Pieces of slices. A compressed stack of large slices with fewer than
    // 8 slices per thread is read in pieces of whole strips (or tiles) handed
    // out to the threads; every piece must land in its place, for strips,
    // tiles, color and planar color, whole stacks and z-ranges. With 11 strips
    // per slice the pieces differ in size (6 + 5 strips on 5 threads).
    {
        struct PC { const char* name; uint64_t x, y, z, spp; const char* comp; uint64_t strip, tile; bool planar; };
        const PC pcs[] = {
            {"pc-lzw-strips", 1024, 1024, 7, 1, "lzw",   64,   0, false},
            {"pc-lzw-11",     1024, 1100, 7, 1, "lzw",  100,   0, false},   // unequal pieces
            {"pc-zstd-tiles", 1040, 1000, 7, 1, "zstd",   0, 128, false},   // ragged tiles
            {"pc-rgb-lzw",    1024,  600, 5, 3, "lzw",   50,   0, false},
            {"pc-planar-lzw", 1024,  600, 5, 3, "lzw",   40,   0, true},
        };
        std::mt19937 qrng(2468u);
        const int prevThreads = omp_get_max_threads();
        for(const PC& c : pcs){
            total++;
            const uint64_t slice = c.x*c.y*c.spp*2;   // 16-bit
            std::vector<uint8_t> src(slice*c.z);
            for(uint64_t i = 0; i < src.size(); i++) src[i] = (uint8_t)(qrng() & 0x3F);
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "slice pieces", "write fixture");
            bool ok = c.planar ? writeLibtiff(path, src.data(), c.x, c.y, c.z, c.spp, 16, 1, COMPRESSION_LZW, (uint32_t)c.strip, 0, true)
                               : !writeTiffParallelWrapper(c.x, c.y, c.z, path.c_str(), src.data(), 16, 0, c.strip, "w", false, std::string(c.comp), 1, c.tile, c.spp);
            struct Read { std::vector<uint64_t> range; uint64_t first, count; };
            const Read reads[] = {{{}, 0, c.z}, {{1, c.z - 1}, 1, c.z - 2}, {{2, c.z}, 2, c.z - 2}};
            for(int t : {2, 3, 5, 6, 8}){
                omp_set_num_threads(t);
                step(c.name, "slice pieces", "full and z-range reads, both layouts");
                for(const Read& r : reads){
                    if(!ok) break;
                    const uint8_t* want = src.data() + r.first*slice;
                    const std::vector<uint8_t> wantFlip = flipped(want, c.x, c.y, r.count, c.spp, 2);
                    void* nf = readTiffParallelWrapperNoXYFlip(path.c_str(), r.range);
                    void* fl = readTiffParallelWrapper(path.c_str(), r.range);
                    ok = nf && fl && std::memcmp(nf, want, r.count*slice) == 0 && std::memcmp(fl, wantFlip.data(), wantFlip.size()) == 0;
                    free(nf); free(fl);
                }
            }
            omp_set_num_threads(prevThreads);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-16s slice pieces\n", c.name);
            else { std::printf("FAIL  %-16s slice pieces  (read back wrong)\n", c.name); failures++; }
        }
    }

    // ---- Color writes: RGB (3 samples) and RGBA (4), each pixel's samples
    // together (chunky). Row-major (z, y, x, c) and MATLAB-layout (y, x, c, z)
    // input must give the same file, as must one thread, and the file must read
    // back in both layouts. The tags are RGB, chunky, and unassociated alpha
    // for RGBA.
    {
        struct CW { const char* name; uint64_t x, y, z, spp, bits; uint16_t fmt; const char* comp; uint64_t strip, tile; };
        const CW cws[] = {
            {"rgb8-none-s7",      40, 41, 3, 3,  8, 1, "none",   7,  0},
            {"rgb8-lzw-auto",    333, 77, 1, 3,  8, 1, "lzw",    0,  0},   // 2D, automatic strips
            {"rgba16-zstd-t16",   50, 37, 2, 4, 16, 1, "zstd", 512, 16},   // ragged tiles
            {"rgbf32-lzw-t32",    70, 45, 3, 3, 32, 3, "lzw",  512, 32},
            {"rgbaf64-none-s5",   61, 29, 2, 4, 64, 3, "none",   5,  0},
            {"rgbi16-zstd-s512", 333, 77, 4, 3, 16, 2, "zstd", 512,  0},
            {"rgba8-none-t16",    33, 70, 2, 4,  8, 1, "none", 512, 16},
        };
        std::mt19937 crng(8642u);
        const int prevThreads = omp_get_max_threads();
        for(const CW& c : cws){
            total++;
            const uint64_t es = c.bits/8, slice = c.x*c.y*c.spp*es;
            std::vector<uint8_t> rm(slice*c.z);
            for(auto& v8 : rm) v8 = (uint8_t)(crng() & 0x3F);   // compressible, and floats stay finite
            const std::vector<uint8_t> cm = flipped(rm.data(), c.x, c.y, c.z, c.spp, es);
            const std::string pa = dir + "/cw_row_" + c.name + ".tif", pb = dir + "/cw_matlab_" + c.name + ".tif",
                              pc = dir + "/cw_one_" + c.name + ".tif";
            step(c.name, "color writes", "row-major, MATLAB-layout and one-thread writes");
            bool ok = !writeTiffParallelWrapper(c.x, c.y, c.z, pa.c_str(), rm.data(), c.bits, 0, c.strip, "w", false, std::string(c.comp), c.fmt, c.tile, c.spp)
                      && !writeTiffParallelWrapper(c.x, c.y, c.z, pb.c_str(), cm.data(), c.bits, 0, c.strip, "w", true, std::string(c.comp), c.fmt, c.tile, c.spp);
            omp_set_num_threads(1);
            ok = ok && !writeTiffParallelWrapper(c.x, c.y, c.z, pc.c_str(), cm.data(), c.bits, 0, c.strip, "w", true, std::string(c.comp), c.fmt, c.tile, c.spp);
            omp_set_num_threads(prevThreads);
            const std::vector<uint8_t> fa = readFileBytes(pa), fb = readFileBytes(pb), fc = readFileBytes(pc);
            const bool same = ok && !fa.empty() && fa == fb && fa == fc;
            uint64_t spp = 0, photometric = 0, planarConfig = 0, extra = 0;
            const bool tags = firstTag(fa, 277, &spp) && spp == c.spp && firstTag(fa, 262, &photometric) && photometric == 2
                              && firstTag(fa, 284, &planarConfig) && planarConfig == 1
                              && (c.spp == 4 ? firstTag(fa, 338, &extra) && extra == 2 : !firstTag(fa, 338, &extra))
                              && getSamplesPerPixel(pa.c_str()) == c.spp;
            step(c.name, "color writes", "read back in both layouts and a z-range");
            void* nf = same ? readTiffParallelWrapperNoXYFlip(pa.c_str(), {}) : nullptr;
            void* fl = same ? readTiffParallelWrapper(pa.c_str()) : nullptr;
            bool back = nf && fl && std::memcmp(nf, rm.data(), rm.size()) == 0 && std::memcmp(fl, cm.data(), cm.size()) == 0;
            free(nf); free(fl);
            if(back && c.z > 1){
                void* part = readTiffParallelWrapperNoXYFlip(pa.c_str(), {1, c.z});
                back = part && std::memcmp(part, rm.data() + slice, slice*(c.z - 1)) == 0;
                free(part);
            }
            std::remove(pa.c_str()); std::remove(pb.c_str()); std::remove(pc.c_str());
            if(same && tags && back) std::printf("PASS  %-16s color writes\n", c.name);
            else { std::printf("FAIL  %-16s color writes  (files same=%d tags=%d read back=%d)\n", c.name, (int)same, (int)tags, (int)back); failures++; }
        }
        // Other sample counts are refused rather than written with RGB tags.
        total++;
        step("bad-samples", "color writes", "2 and 5 samples per pixel");
        std::vector<uint8_t> small(16*16*5);
        const std::string bp = dir + "/bad_samples.tif";
        const bool refused = writeTiffParallelWrapper(16, 16, 1, bp.c_str(), small.data(), 8, 0, 0, "w", false, "lzw", 1, 0, 2) != 0
                             && writeTiffParallelWrapper(16, 16, 1, bp.c_str(), small.data(), 8, 0, 0, "w", false, "lzw", 1, 0, 5) != 0;
        std::remove(bp.c_str());
        if(refused) std::printf("PASS  %-16s color writes\n", "bad-samples");
        else { std::printf("FAIL  %-16s color writes  (2 or 5 samples per pixel accepted)\n", "bad-samples"); failures++; }
    }

    // ---- Planar color (PLANARCONFIG=2), each color stored as its own image.
    // Every reader returns the same layouts as for chunky color: (z, y, x, c)
    // no-flip and (y, x, c, z) flip. libtiff writes the fixtures in several
    // codecs, as strips of one row, several rows or a whole plane and as tiles,
    // so the per-strip, back-to-back uncompressed (raw) and tiled paths all
    // run, along with 2D images, z-ranges and the scanline fallbacks.
    {
        struct PL { const char* name; uint64_t x, y, z, spp, bits; uint16_t fmt, comp; uint32_t rps, tile; bool be; };
        const PL pls[] = {
            {"pl-rgb8-lzw-r5",      40,  41, 3, 3,  8, 1, COMPRESSION_LZW,           5,           0, false},
            {"pl-rgba16-zstd-t16",  50,  37, 3, 4, 16, 1, COMPRESSION_ZSTD,          0,          16, false},
            {"pl-rgb16-none-r7",   300,  41, 3, 3, 16, 1, COMPRESSION_NONE,          7,           0, false},
            {"pl-rgb16-none-be",   300,  41, 3, 3, 16, 1, COMPRESSION_NONE,          3,           0, true},
            {"pl-rgbf32-zip-r1",    33,  29, 2, 3, 32, 3, COMPRESSION_ADOBE_DEFLATE, 1,           0, false},
            {"pl-rgbaf64-none-1s",  45,  23, 2, 4, 64, 3, COMPRESSION_NONE,          0xFFFFFFFFu, 0, false},   // one strip per color
            {"pl-2ch-u16-lzw-t32",  70,  45, 2, 2, 16, 1, COMPRESSION_LZW,           0,          32, false},
            {"pl-rgb8-pack-2d",    130, 200, 1, 3,  8, 1, COMPRESSION_PACKBITS,     64,           0, false},
            {"pl-rgba8-none-2d",   300, 100, 1, 4,  8, 1, COMPRESSION_NONE,         10,           0, false},
        };
        std::mt19937 prng(97531u);
        for(const PL& c : pls){
            total++;
            const uint64_t es = c.bits/8, slice = c.x*c.y*c.spp*es;
            std::vector<uint8_t> src(slice*c.z);
            for(auto& v8 : src) v8 = (uint8_t)prng();
            if(c.bits == 32) for(uint64_t i = 0; i < src.size(); i += 4) src[i + 3] &= 0x3F;   // keep floats finite
            if(c.bits == 64) for(uint64_t i = 0; i < src.size(); i += 8) src[i + 7] &= 0x3F;
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "planar", "write fixture");
            bool ok = writeLibtiff(path, src.data(), c.x, c.y, c.z, c.spp, c.bits, c.fmt, c.comp, c.rps, c.tile, true, c.be);
            uint64_t* dims = ok ? getImageSize(path.c_str()) : nullptr;
            ok = ok && dims && dims[0] == c.y && dims[1] == c.x && dims[2] == c.z && getSamplesPerPixel(path.c_str()) == c.spp;
            free(dims);
            step(c.name, "planar", "full, z-range and single-slice reads, both layouts");
            struct Read { std::vector<uint64_t> range; uint64_t first, count; };
            std::vector<Read> reads = {{{}, 0, c.z}};
            if(c.z > 1){ reads.push_back({{1, c.z}, 1, c.z - 1}); reads.push_back({{c.z - 1}, c.z - 1, 1}); }
            for(const Read& r : reads){
                if(!ok) break;
                const uint8_t* want = src.data() + r.first*slice;
                const std::vector<uint8_t> wantFlip = flipped(want, c.x, c.y, r.count, c.spp, es);
                void* nf = readTiffParallelWrapperNoXYFlip(path.c_str(), r.range);
                void* fl = readTiffParallelWrapper(path.c_str(), r.range);
                ok = nf && fl && std::memcmp(nf, want, r.count*slice) == 0 && std::memcmp(fl, wantFlip.data(), wantFlip.size()) == 0;
                free(nf); free(fl);
            }
            // The scanline fallbacks read strips only; libtiff has no scanlines for tiles.
            bool fb = true;
            if(ok && !c.tile){
                step(c.name, "planar", "scanline fallbacks");
                const uint64_t last = c.z - 1;
                const std::vector<uint8_t> lastSlice(src.begin() + last*slice, src.end());
                fb = fallbackMatches(false, path, c.x, c.y, c.z, c.spp, c.bits, 0, false, src)
                     && fallbackMatches(false, path, c.x, c.y, c.z, c.spp, c.bits, 0, true, flipped(src.data(), c.x, c.y, c.z, c.spp, es))
                     && fallbackMatches(true, path, c.x, c.y, 1, c.spp, c.bits, last, false, lastSlice)
                     && fallbackMatches(true, path, c.x, c.y, 1, c.spp, c.bits, last, true, flipped(lastSlice.data(), c.x, c.y, 1, c.spp, es));
            }
            std::remove(path.c_str());
            if(ok && fb) std::printf("PASS  %-16s planar\n", c.name);
            else { std::printf("FAIL  %-16s planar  (reads=%d fallbacks=%d)\n", c.name, (int)ok, (int)fb); failures++; }
        }

        // Many slices with few threads (on Linux each thread reads its own block
        // and then takes slices from the others), and short stacks of large
        // slices, which are read slice by slice with every thread.
        const int prevThreads = omp_get_max_threads();
        struct PT { const char* name; uint64_t x, y, z; uint16_t comp; uint32_t rps; std::vector<int> threads; };
        const PT pts[] = {
            {"pl-many-none",    24,   17, 37, COMPRESSION_NONE,    5, {2, 3, 5, prevThreads}},
            {"pl-many-lzw",     24,   17, 37, COMPRESSION_LZW,     5, {2, 3, 5, prevThreads}},
            {"pl-short-lzw",  1200, 1200,  2, COMPRESSION_LZW,    64, {8}},   // 4.3 MB slices
            {"pl-short-none", 2400, 2400,  2, COMPRESSION_NONE, 2400, {8}},   // 17 MB slices, one strip per color
        };
        for(const PT& c : pts){
            total++;
            const uint64_t slice = c.x*c.y*3;
            std::vector<uint8_t> src(slice*c.z);
            for(uint64_t i = 0; i < src.size(); i++) src[i] = (uint8_t)(prng() & 0x7F);
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "planar", "write fixture");
            bool ok = writeLibtiff(path, src.data(), c.x, c.y, c.z, 3, 8, 1, c.comp, c.rps, 0, true);
            const std::vector<uint8_t> wantFlip = flipped(src.data(), c.x, c.y, c.z, 3, 1);
            const std::vector<uint8_t> wantTailFlip = flipped(src.data() + slice, c.x, c.y, c.z - 1, 3, 1);
            for(int t : c.threads){
                if(!ok) break;
                omp_set_num_threads(t);
                step(c.name, "planar", "full and z-range reads, both layouts");
                void* nf = readTiffParallelWrapperNoXYFlip(path.c_str(), {});
                void* fl = readTiffParallelWrapper(path.c_str());
                void* rg = readTiffParallelWrapperNoXYFlip(path.c_str(), {1, c.z});
                void* rf = readTiffParallelWrapper(path.c_str(), {1, c.z});
                ok = nf && fl && rg && rf
                     && std::memcmp(nf, src.data(), src.size()) == 0 && std::memcmp(fl, wantFlip.data(), wantFlip.size()) == 0
                     && std::memcmp(rg, src.data() + slice, slice*(c.z - 1)) == 0 && std::memcmp(rf, wantTailFlip.data(), wantTailFlip.size()) == 0;
                free(nf); free(fl); free(rg); free(rf);
            }
            omp_set_num_threads(prevThreads);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-16s planar\n", c.name);
            else { std::printf("FAIL  %-16s planar  (read back wrong)\n", c.name); failures++; }
        }
    }

    // ---- RowsPerStrip past the image height. With 2^32 - 1, the TIFF default
    // for a single strip, flip reads sized their buffers from it and a
    // compressed single-strip image crashed; planar files, which libtiff never
    // splits into smaller strips, hit it uncompressed too.
    {
        struct RP { const char* name; uint64_t x, y, z, spp, bits; uint16_t comp; uint32_t rps; bool planar; };
        const RP rps[] = {
            {"rps-max-lzw-2d",  300, 200, 1, 1, 16, COMPRESSION_LZW,  0xFFFFFFFFu, false},
            {"rps-max-zstd-3d", 120,  50, 3, 1,  8, COMPRESSION_ZSTD, 0xFFFFFFFFu, false},
            {"rps-big-rgb-lzw",  90,  60, 2, 3,  8, COMPRESSION_LZW,  1000,        false},
            {"rps-max-planar",   90,  60, 2, 3, 16, COMPRESSION_NONE, 0xFFFFFFFFu, true},
        };
        std::mt19937 rrng(1357u);
        for(const RP& c : rps){
            total++;
            const uint64_t es = c.bits/8;
            std::vector<uint8_t> src(c.x*c.y*c.z*c.spp*es);
            for(auto& v8 : src) v8 = (uint8_t)(rrng() & 0x7F);
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "rows per strip", "write fixture + reads, both layouts");
            bool ok = writeLibtiff(path, src.data(), c.x, c.y, c.z, c.spp, c.bits, 1, c.comp, c.rps, 0, c.planar);
            void* nf = ok ? readTiffParallelWrapperNoXYFlip(path.c_str(), {}) : nullptr;
            void* fl = ok ? readTiffParallelWrapper(path.c_str()) : nullptr;
            const std::vector<uint8_t> cm = flipped(src.data(), c.x, c.y, c.z, c.spp, es);
            ok = nf && fl && std::memcmp(nf, src.data(), src.size()) == 0 && std::memcmp(fl, cm.data(), cm.size()) == 0;
            free(nf); free(fl);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-16s rows per strip\n", c.name);
            else { std::printf("FAIL  %-16s rows per strip  (read back wrong)\n", c.name); failures++; }
        }
    }

    // ---- Write failures must be reported instead of leaving a broken file and
    // returning success.
    {
        const uint64_t fx = 128, fy = 128, fz = 8;
        std::vector<uint16_t> fv(fx*fy*fz);
        for(uint64_t i = 0; i < fv.size(); i++) fv[i] = (uint16_t)(i*2654435761u >> 7);
        // A folder that cannot exist: the path runs through a regular file.
        total++;
        const std::string blocker = dir + "/not_a_folder.txt";
        if(FILE* f = std::fopen(blocker.c_str(), "wb")){ std::fputs("x", f); std::fclose(f); }
        const std::string inside = blocker + "/sub/out.tif";
        step("bad-folder", "write failures", "write below a regular file");
        const bool badFolder = writeTiffParallelHelper(inside.c_str(), fv.data(), 16, "w", fx, fy, fz, 0, false, "lzw", 1, 0) != 0;
        std::remove(blocker.c_str());
        if(badFolder) std::printf("PASS  %-14s write failures\n", "bad-folder");
        else { std::printf("FAIL  %-14s write failures  (reported success)\n", "bad-folder"); failures++; }
#ifdef __linux__
        // A device that rejects every write.
        total++;
        step("dev-full", "write failures", "write to /dev/full");
        const bool devFull = writeTiffParallelWrapper(fx, fy, fz, "/dev/full", fv.data(), 16, 0, 16, "w", false, "none", 1, 0) != 0;
        if(devFull) std::printf("PASS  %-14s write failures\n", "dev-full");
        else { std::printf("FAIL  %-14s write failures  (reported success)\n", "dev-full"); failures++; }
#endif
#ifndef _WIN32
        // Running out of space partway through: lower the file-size limit so
        // writes past it fail (with SIGXFSZ ignored they return an error instead
        // of killing the process), in both the parallel and one-thread writers.
        const std::string partial = dir + "/partial_write.tif";
        struct rlimit oldLimit;
        getrlimit(RLIMIT_FSIZE, &oldLimit);
        void (*oldHandler)(int) = std::signal(SIGXFSZ, SIG_IGN);
        const int prevThreads = omp_get_max_threads();
        const int threadCounts[] = {prevThreads, 1};
        for(int t : threadCounts){
            for(const char* comp : {"none", "zstd"}){
                total++;
                struct rlimit lim = oldLimit;
                lim.rlim_cur = 64*1024;   // the volume is 256 KB uncompressed, well above this compressed
                step("partial", comp, "write past a 64 KB file-size limit");
                omp_set_num_threads(t);
                std::vector<uint16_t> noisy(fv.size());
                std::mt19937 nrng(7u);
                for(auto& v16 : noisy) v16 = (uint16_t)nrng();   // incompressible, so zstd output exceeds the limit too
                setrlimit(RLIMIT_FSIZE, &lim);
                const bool reported = writeTiffParallelWrapper(fx, fy, fz, partial.c_str(), noisy.data(), 16, 0, 16, "w", false, std::string(comp), 1, 0) != 0;
                setrlimit(RLIMIT_FSIZE, &oldLimit);
                omp_set_num_threads(prevThreads);
                std::remove(partial.c_str());
                if(reported) std::printf("PASS  partial-%-6s t%-3d write failures\n", comp, t);
                else { std::printf("FAIL  partial-%-6s t%-3d write failures  (reported success)\n", comp, t); failures++; }
            }
        }
        std::signal(SIGXFSZ, oldHandler);
#endif
    }

    // ---- LZW. The library decodes LZW itself unless a file needs something
    // only libtiff does (a predictor, the other bit order, big-endian samples),
    // so libtiff-written files of each kind are read back in both layouts. And
    // what the library writes must decode with libtiff alone. The data repeats
    // with some noise (long strings, full tables) and ends with a random slice
    // (codes longer than the bytes they stand for).
    {
        std::mt19937 lrng(8642u);
        auto lzwData = [&](uint64_t bytes, uint64_t es, uint64_t slice, uint64_t bits){
            std::vector<uint8_t> v(bytes);
            for(uint64_t i = 0; i < bytes; i++)
                v[i] = (bytes > slice && i >= bytes - slice) ? (uint8_t)lrng() : (uint8_t)(((i/es) % 97)/3 + (lrng() & 3));
            if(bits == 32) for(uint64_t i = 0; i < bytes; i += 4) v[i + 3] &= 0x3F;   // keep floats finite
            return v;
        };
        struct LZ { const char* name; uint64_t x, y, z, spp, bits; uint16_t fmt; uint32_t rps, tile; bool planar, be; uint16_t predictor, fillOrder; };
        const LZ lzs[] = {
            {"lzw-strips",     301, 203, 3, 1, 16, 1, 37,          0, false, false, PREDICTOR_NONE,          FILLORDER_MSB2LSB},
            {"lzw-one-strip",  301, 203, 2, 1,  8, 1, 0xFFFFFFFFu, 0, false, false, PREDICTOR_NONE,          FILLORDER_MSB2LSB},
            {"lzw-tiles",      301, 203, 2, 1, 16, 1, 0,          64, false, false, PREDICTOR_NONE,          FILLORDER_MSB2LSB},
            {"lzw-planar",     301, 203, 2, 3,  8, 1, 50,          0, true,  false, PREDICTOR_NONE,          FILLORDER_MSB2LSB},
            {"lzw-predictor",  301, 203, 3, 1, 16, 1, 37,          0, false, false, PREDICTOR_HORIZONTAL,    FILLORDER_MSB2LSB},
            {"lzw-float-pred", 301, 203, 2, 1, 32, 3, 37,          0, false, false, PREDICTOR_FLOATINGPOINT, FILLORDER_MSB2LSB},
            {"lzw-lsb2msb",    301, 203, 3, 1, 16, 1, 37,          0, false, false, PREDICTOR_NONE,          FILLORDER_LSB2MSB},
            {"lzw-big-endian", 301, 203, 3, 1, 16, 1, 37,          0, false, true,  PREDICTOR_NONE,          FILLORDER_MSB2LSB},
        };
        for(const LZ& c : lzs){
            total++;
            const uint64_t es = c.bits/8, slice = c.x*c.y*c.spp*es;
            const std::vector<uint8_t> src = lzwData(slice*c.z, es, slice, c.bits);
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "lzw", "write fixture with libtiff");
            bool ok = writeLibtiff(path, src.data(), c.x, c.y, c.z, c.spp, c.bits, c.fmt, COMPRESSION_LZW, c.rps, c.tile,
                                   c.planar, c.be, c.predictor, c.fillOrder);
            step(c.name, "lzw", "read with the library, both layouts");
            void* nf = ok ? readTiffParallelWrapperNoXYFlip(path.c_str(), {}) : nullptr;
            void* fl = ok ? readTiffParallelWrapper(path.c_str(), {}) : nullptr;
            const std::vector<uint8_t> wantFlip = flipped(src.data(), c.x, c.y, c.z, c.spp, es);
            ok = nf && fl && std::memcmp(nf, src.data(), src.size()) == 0 && std::memcmp(fl, wantFlip.data(), wantFlip.size()) == 0;
            free(nf); free(fl);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-16s lzw read\n", c.name);
            else { std::printf("FAIL  %-16s lzw read  (read back wrong)\n", c.name); failures++; }
        }
        struct LW { const char* name; uint64_t x, y, z, spp, bits; uint16_t fmt; uint64_t tile; };
        const LW lws[] = {
            {"lzw-lib-u16",   1000, 700, 3, 1, 16, 1,   0},
            {"lzw-lib-u8",     777, 333, 2, 1,  8, 1,   0},
            {"lzw-lib-f32",    512, 300, 2, 1, 32, 3,   0},
            {"lzw-lib-rgb",    300, 200, 2, 3,  8, 1,   0},
            {"lzw-lib-tiles",  600, 500, 2, 1, 16, 1, 128},
        };
        for(const LW& c : lws){
            total++;
            const uint64_t es = c.bits/8, px = c.spp*es, slice = c.x*c.y*px;
            const std::vector<uint8_t> src = lzwData(slice*c.z, es, slice, c.bits);
            const std::string path = dir + "/" + c.name + ".tif";
            step(c.name, "lzw", "write with the library");
            bool ok = !writeTiffParallelWrapper(c.x, c.y, c.z, path.c_str(), src.data(), c.bits, 0, 0, "w", false, "lzw", c.fmt, c.tile, c.spp);
            step(c.name, "lzw", "decode with libtiff");
            TIFF* tif = ok ? TIFFOpen(path.c_str(), "r") : NULL;
            ok = tif != NULL;
            std::vector<uint8_t> buf;
            for(uint64_t k = 0; ok && k < c.z; k++){
                ok = TIFFSetDirectory(tif, (tdir_t)k);
                const uint8_t* want = src.data() + k*slice;
                if(ok && c.tile){
                    buf.resize((size_t)TIFFTileSize(tif));
                    for(uint64_t ty = 0; ok && ty < c.y; ty += c.tile)
                        for(uint64_t tx = 0; ok && tx < c.x; tx += c.tile){
                            ok = TIFFReadEncodedTile(tif, TIFFComputeTile(tif, (uint32_t)tx, (uint32_t)ty, 0, 0), buf.data(), (tmsize_t)buf.size()) >= 0;
                            const uint64_t w = std::min<uint64_t>(c.tile, c.x - tx);
                            for(uint64_t r = 0; ok && r < c.tile && ty + r < c.y; r++)
                                ok = std::memcmp(&buf[r*c.tile*px], want + ((ty + r)*c.x + tx)*px, w*px) == 0;
                        }
                }
                else if(ok){
                    buf.resize((size_t)TIFFStripSize(tif));
                    uint64_t at = 0;
                    for(uint32_t st = 0; ok && st < TIFFNumberOfStrips(tif); st++){
                        const tmsize_t n = TIFFReadEncodedStrip(tif, st, buf.data(), (tmsize_t)buf.size());
                        ok = n > 0 && at + (uint64_t)n <= slice && std::memcmp(buf.data(), want + at, (size_t)n) == 0;
                        at += ok ? (uint64_t)n : 0;
                    }
                    ok = ok && at == slice;
                }
            }
            if(tif) TIFFClose(tif);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-16s lzw decoded by libtiff\n", c.name);
            else { std::printf("FAIL  %-16s lzw decoded by libtiff  (differs from what was written)\n", c.name); failures++; }
        }
    }

    // ---- A leading ~ or ~name is that home folder, and nothing else in a path
    // is expanded (expandTilde, which the MATLAB mex files call on Linux and
    // macOS): the wordexp it used expanded any path with a ~ anywhere as a shell
    // word, so it cut the path at spaces, crashed on parentheses, substituted
    // variables and ran commands in $(...) and backquotes. Folders of such names
    // work with the library itself, which expands nothing.
    {
        const std::string ran = dir + "/tilde_ran";
        std::remove(ran.c_str());
#ifndef _WIN32
        const char* h0 = getenv("HOME");
        const std::string home0 = h0 ? h0 : "";
        const bool hadHome = h0 != nullptr;
        auto expect = [&](const std::string& in, const std::string& want){
            total++;
            step("tilde", "expandTilde", in.c_str());
            const std::string got = expandTilde(in);
            if(got == want) std::printf("PASS  %-14s \"%s\"\n", "tilde", in.c_str());
            else { std::printf("FAIL  %-14s \"%s\" gave \"%s\", not \"%s\"\n", "tilde", in.c_str(), got.c_str(), want.c_str()); failures++; }
        };
        // (a user's home folder from the user database, the current user's for nullptr, without trailing slashes)
        auto userHome = [](const char* name, std::string& home, std::string& user){
            std::vector<char> buf(1 << 16);
            struct passwd pw, *found = nullptr;
            const int err = name ? getpwnam_r(name, &pw, buf.data(), buf.size(), &found)
                                 : getpwuid_r(getuid(), &pw, buf.data(), buf.size(), &found);
            if(err || !found || !found->pw_dir) return false;
            home = found->pw_dir;
            user = found->pw_name ? found->pw_name : "";
            while(!home.empty() && home.back() == '/') home.pop_back();
            return true;
        };
        setenv("HOME", "/h/one", 1);
        expect("~", "/h/one");
        expect("~/", "/h/one/");
        expect("~/a b (c)/x~y $HOME `id`.tif", "/h/one/a b (c)/x~y $HOME `id`.tif");
        const std::vector<std::string> kept = {"/data/run~2 (copy)/a.tif", "til~de (x)/a.tif", "a/~/b", "x~y", "", "$HOME/~",
            "~nosuchuser_cpptiff_rt/x", "~ /x", "a~b/$(touch " + ran + ")", "a~b/`touch " + ran + "`", "~$(touch " + ran + ")"};
        for(const std::string& kp : kept) expect(kp, kp);
        setenv("HOME", "/h/two//", 1);
        expect("~/x", "/h/two/x");
        expect("~", "/h/two");
        setenv("HOME", "/", 1);
        expect("~", "/");
        expect("~/x", "/x");
        // (~name is that user's home folder whatever HOME is; without HOME, ~ is the current user's)
        std::string uh, un;
        if(userHome("root", uh, un)){
            expect("~root", uh.empty() ? std::string("/") : uh);
            expect("~root/x y", uh + "/x y");
        }
        unsetenv("HOME");
        if(userHome(nullptr, uh, un)){
            expect("~/x", uh + "/x");
            if(!un.empty()) expect("~" + un + "/x", uh + "/x");
        }
        if(hadHome) setenv("HOME", home0.c_str(), 1);
        else unsetenv("HOME");
#endif
        // Folders of such names, written and read through the library
        const uint64_t tx = 40, ty = 24, tz = 3;
        std::vector<uint16_t> tv(tx*ty*tz);
        for(uint64_t i = 0; i < tv.size(); i++) tv[i] = (uint16_t)(i*977u + 13u);
        std::vector<std::string> names = {"til~de (x)", "run~2 copy", "a~b $HOME `id`", "~c"};
#ifndef _WIN32
        names.push_back("a~b $(touch " + ran + ")");
        names.push_back("x~y `touch " + ran + "`");
#endif
        for(const std::string& nm : names){
            total++;
            const std::string path = dir + "/" + nm + "/a.tif";
            step("tilde-dir", nm.c_str(), "write and read in a folder of such a name");
            bool ok = !writeTiffParallelHelper(path.c_str(), tv.data(), 16, "w", tx, ty, tz, 0, false, "lzw", 1, 0);
            TiffInfo ti;
            ok = ok && !getTiffInfo(path.c_str(), ti) && ti.z == tz;
            void* back = ok ? readTiffParallelWrapperNoXYFlip(path.c_str(), {}) : nullptr;
            ok = back && std::memcmp(back, tv.data(), tv.size()*2) == 0;
            free(back);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-14s \"%s\"\n", "tilde-dir", nm.c_str());
            else { std::printf("FAIL  %-14s \"%s\"\n", "tilde-dir", nm.c_str()); failures++; }
        }
        total++;
        FILE* rf = std::fopen(ran.c_str(), "rb");
        if(!rf) std::printf("PASS  %-14s no command in a path ran\n", "tilde");
        else { std::fclose(rf); std::printf("FAIL  %-14s a command in a path ran\n", "tilde"); failures++; }
    }

    // ---- Paths are UTF-8 on every platform: on Windows the library opens them with
    // the wide-character API (its narrow functions read a path in the ANSI code
    // page, so that a folder named with an accented or a CJK letter could not be
    // opened or written to). A stack, one slice of it, its size, and an ImageJ
    // stack, in folders named "café µm" and "日本", the file found where its name says.
    {
        const uint64_t ux = 40, uy = 24, uz = 3;
        std::vector<uint16_t> uv(ux*uy*uz);
        for(uint64_t i = 0; i < uv.size(); i++) uv[i] = (uint16_t)(i*2654435761u >> 5);
        const char* folders[] = {"caf\xc3\xa9 \xc2\xb5m", "\xe6\x97\xa5\xe6\x9c\xac"};
        for(const char* folder : folders){
            const std::string base = dir + "/" + folder;
            const std::string stack = base + "/stack.tif", ij = base + "/imagej.tif";
            total++;
            step("utf8-path", folder, "write, find and read a file in a folder named in another script");
            bool ok = !writeTiffParallelHelper(stack.c_str(), uv.data(), 16, "w", ux, uy, uz, 0, false, "lzw", 1, 0);
            FILE* f = ok ? openUtf8(stack, "rb") : nullptr;
            const bool found = f != nullptr;
            if(f) std::fclose(f);
            TiffInfo ti;
            ok = ok && found && !getTiffInfo(stack.c_str(), ti) && ti.z == uz && ti.x == ux && ti.y == uy;
            void* all = ok ? readTiffParallelWrapperNoXYFlip(stack.c_str(), {}) : nullptr;
            void* one = ok ? readTiffParallelWrapperNoXYFlip(stack.c_str(), {1}) : nullptr;
            ok = all && one && std::memcmp(all, uv.data(), uv.size()*2) == 0 && std::memcmp(one, uv.data() + ux*uy, ux*uy*2) == 0;
            free(all); free(one);
            uint64_t* dims = ok ? getImageSize(stack.c_str()) : nullptr;
            ok = dims && dims[0] == uy && dims[1] == ux && dims[2] == uz;
            free(dims);
            // (the ImageJ reader opens the file itself)
            ok = ok && writeImageJTiff(ij, reinterpret_cast<const uint8_t*>(uv.data()), ux, uy, uz, 1, 16, false);
            void* ijBack = ok ? readTiffParallelWrapperNoXYFlip(ij.c_str(), {}) : nullptr;
            ok = ijBack && std::memcmp(ijBack, uv.data(), uv.size()*2) == 0;
            free(ijBack);
            if(ok) std::printf("PASS  %-14s %s\n", "utf8-path", folder);
            else { std::printf("FAIL  %-14s %s  (written and found where named: %d)\n", "utf8-path", folder, (int)found); failures++; }
        }
    }

    // ---- Arguments the writer and the readers take, and refuse. Compression
    // names are read in any case ("ZSTD" and "NONE" were written as LZW, like
    // any unknown name, which now fails); an image without pixels or slices
    // fails, leaving no file (Python's writer had written one slice from the
    // memory past an empty array); and slices past the end fail with an error of
    // their own, not each reader thread's "failed to open".
    {
        const uint64_t ax = 40, ay = 30, az = 4;
        std::vector<uint16_t> av(ax*ay*az);
        for(uint64_t i = 0; i < av.size(); i++) av[i] = (uint16_t)(i*40503u >> 3);
        struct CN { const char* name; uint64_t tag; };
        const CN cns[] = {{"ZSTD", COMPRESSION_ZSTD}, {"Lzw", COMPRESSION_LZW}, {"NONE", COMPRESSION_NONE}, {"", COMPRESSION_NONE}};
        for(const CN& c : cns){
            total++;
            const std::string path = dir + "/compression_name.tif";
            step("comp-name", c.name, "write with the name in another case");
            bool ok = !writeTiffParallelWrapper(ax, ay, az, path.c_str(), av.data(), 16, 0, 0, "w", false, std::string(c.name), 1, 0);
            uint64_t tag = 0;
            ok = ok && firstTag(readFileBytes(path), 259, &tag) && tag == c.tag;
            void* back = ok ? readTiffParallelWrapperNoXYFlip(path.c_str(), {}) : nullptr;
            ok = back && std::memcmp(back, av.data(), av.size()*2) == 0;
            free(back);
            std::remove(path.c_str());
            if(ok) std::printf("PASS  %-14s compression \"%s\"\n", "comp-name", c.name);
            else { std::printf("FAIL  %-14s compression \"%s\"  (tag %llu)\n", "comp-name", c.name, (unsigned long long)tag); failures++; }
        }
        struct RF { const char* name; uint64_t x, y, z, start; const char* comp; bool single; };
        const RF rfs[] = {
            {"comp-jpeg",    ax, ay, az, 0,  "jpeg", false},
            {"comp-lzw2",    ax, ay, az, 0,  "lzw2", false},
            {"comp-single",  ax, ay, az, 0,  "zip",  true},    // the one-thread writer
            {"empty-x",       0, ay, az, 0,  "lzw",  false},
            {"empty-y",      ax,  0, az, 0,  "none", false},
            {"empty-z",      ax, ay,  0, 0,  "zstd", false},
            {"empty-start",  ax, ay, az, az, "lzw",  false},
            {"empty-single", ax,  0, az, 0,  "lzw",  true},
        };
        for(const RF& c : rfs){
            total++;
            const std::string path = dir + "/" + c.name + ".tif";
            std::remove(path.c_str());
            step(c.name, "refused writes", "a write that must fail");
            const bool failed = c.single
                ? writeTiffSingle(c.x, c.y, c.z, path.c_str(), av.data(), nullptr, 16, c.start, 0, "w", false, std::string(c.comp)) != 0
                : writeTiffParallelWrapper(c.x, c.y, c.z, path.c_str(), av.data(), 16, c.start, 0, "w", false, std::string(c.comp), 1, 0) != 0;
            FILE* f = std::fopen(path.c_str(), "rb");
            const bool noFile = !f;
            if(f) std::fclose(f);
            std::remove(path.c_str());
            if(failed && noFile) std::printf("PASS  %-14s refused write\n", c.name);
            else { std::printf("FAIL  %-14s refused write  (failed=%d, file left=%d)\n", c.name, (int)failed, (int)!noFile); failures++; }
        }
        // Slice ranges: the last slice, the last two and every slice read, in
        // both layouts; one past the end, an empty or reversed range, and three
        // numbers fail.
        const std::string path = dir + "/slice_ranges.tif";
        const bool made = !writeTiffParallelWrapper(ax, ay, az, path.c_str(), av.data(), 16, 0, 0, "w", false, "lzw", 1, 0);
        const std::vector<uint8_t> avBytes(reinterpret_cast<const uint8_t*>(av.data()), reinterpret_cast<const uint8_t*>(av.data() + av.size()));
        struct RG { std::vector<uint64_t> range; bool good; };
        const RG rgs[] = {{{az - 1}, true}, {{az - 2, az}, true}, {{0, az}, true}, {{az}, false}, {{0, az + 1}, false},
                          {{az - 1, az + 1}, false}, {{2, 2}, false}, {{3, 1}, false}, {{0, 1, 2}, false}};
        for(const RG& r : rgs){
            total++;
            std::string text;
            for(size_t k = 0; k < r.range.size(); k++) text += (k ? "," : "") + std::to_string(r.range[k]);
            step("slice-range", text.c_str(), r.good ? "a range that reads" : "a range that must fail");
            void* nf = made ? readTiffParallelWrapperNoXYFlip(path.c_str(), r.range) : nullptr;
            void* fl = made ? readTiffParallelWrapper(path.c_str(), r.range) : nullptr;
            bool ok = made;
            if(r.good){
                const uint64_t first = r.range[0], count = r.range.size() == 2 ? r.range[1] - r.range[0] : 1, slice = ax*ay*2;
                const std::vector<uint8_t> wantFlip = flipped(avBytes.data() + first*slice, ax, ay, count, 1, 2);
                ok = ok && nf && fl && std::memcmp(nf, avBytes.data() + first*slice, count*slice) == 0
                        && std::memcmp(fl, wantFlip.data(), wantFlip.size()) == 0;
            }
            else ok = ok && !nf && !fl;
            free(nf); free(fl);
            if(ok) std::printf("PASS  %-14s slices {%s}\n", "slice-range", text.c_str());
            else { std::printf("FAIL  %-14s slices {%s}  (%s)\n", "slice-range", text.c_str(), r.good ? "read back wrong" : "did not fail"); failures++; }
        }
        std::remove(path.c_str());
    }

    // ---- Deflate strips and tiles that hold more than the image takes: its values, and nothing left over from
    // another strip or from the memory the read got (libtiff left those there and called it a success)
    for(const uint32_t tile : {0u, 16u}){
        total++;
        const uint32_t lx = 48, ly = 44, lz = 3;
        const char* what = tile ? "tiles" : "strips";
        const std::string lp = dir + "/long_deflate_" + what + ".tif";
        step("long-deflate", what, "write + reads");
        std::vector<uint8_t> ld((size_t)lx*ly*lz);
        for(uint8_t& v : ld) v = (uint8_t)byteDist(rng);
        const bool setup = writeLongDeflate(lp, ld.data(), lx, ly, lz, 16, tile);
        const std::vector<uint8_t> lf = flipped(ld.data(), lx, ly, lz, 1, 1);
        void* all = readTiffParallelWrapperNoXYFlip(lp.c_str(), {});
        void* flip = readTiffParallelWrapper(lp.c_str(), {});
        void* one = readTiffParallelWrapperNoXYFlip(lp.c_str(), {1});
        const bool a = all && !std::memcmp(all, ld.data(), ld.size()), f = flip && !std::memcmp(flip, lf.data(), lf.size()),
                   o = one && !std::memcmp(one, ld.data() + (size_t)lx*ly, (size_t)lx*ly);
        if(setup && a && f && o) std::printf("PASS  %-14s %s that hold more than the image takes\n", "long-deflate", what);
        else { std::printf("FAIL  %-14s %s that hold more than the image takes  (setup=%d full=%d flip=%d page=%d)\n", "long-deflate", what, (int)setup, (int)a, (int)f, (int)o); failures++; }
        free(all); free(flip); free(one);
        std::remove(lp.c_str());
    }

    // ---- Deflate strips and tiles by how their data end (CPU reads only): damaged data that are longer than
    // their strip and then stop, break or have a wrong checksum fail the read (it gave the wrong values), as a wrong
    // checksum does; longer data with a right one, a short last strip stored whole and data without a checksum are read.
    // The documented limit: a last or only strip that could hold more rows beyond the image's than 2 % of them is read as before
    // where its data go on for more than 2 % of the image, also when they are damaged or their checksum is wrong
    {
        // (rest: the bytes of more data, -1: 2 % of the image, -2: a byte over them)
        struct { const char* name; ZipEnd end; bool whole; int rest = 37; } const ends[] = {
            {"sound",                          ZipEnd::Sound,        false},
            {"wrong checksum",                 ZipEnd::WrongSum,     false},
            {"no checksum",                    ZipEnd::NoSum,        false},
            {"longer, right checksum",         ZipEnd::LongSound,    false},
            {"more data, no end",              ZipEnd::MoreStops,    false},
            {"more data, wrong checksum",      ZipEnd::MoreWrongSum, false},
            {"more data, a bad block",         ZipEnd::MoreBadBlock, false},
            {"more data, 2 %, no end",         ZipEnd::MoreStops,    false, -1},
            {"more data, 2 %, wrong checksum", ZipEnd::MoreWrongSum, false, -1},
            {"more data, over 2 %, no end",    ZipEnd::MoreStops,    false, -2},
            {"last whole",                     ZipEnd::Sound,        true},
            {"last whole, no checksum",        ZipEnd::NoSum,        true},
            {"last whole, wrong checksum",     ZipEnd::WrongSum,     true},
            {"last whole, more data, no end",  ZipEnd::MoreStops,    true}};
        // (rps 60: one strip that could hold more rows than the image; 1152 rows by 14: 10 rows more, under 2 %)
        struct { uint32_t x, y, rps, tile; } const shapes[] = {
            {40, 44, 1, 0}, {40, 44, 7, 0}, {40, 44, 16, 0}, {40, 44, 43, 0}, {40, 44, 60, 0}, {40, 44, 0xFFFFFFFFu, 0},
            {8, 1025, 1024, 0}, {8, 1153, 128, 0}, {8, 1152, 14, 0}, {40, 44, 16, 16}};
        const std::string ep = dir + "/ended_deflate.tif";
        for(const auto& e : ends) for(const bool tiles : {false, true}){
            if(tiles && (e.whole || e.end == ZipEnd::NoSum)) continue;   // (a tile without a checksum is an error, as before)
            total++;
            std::string bad;
            for(const auto& g : shapes) for(const uint16_t predictor : {PREDICTOR_NONE, PREDICTOR_HORIZONTAL}) for(const uint32_t z : {1u, 3u}) for(const uint32_t spp : {1u, 3u}){
                if((g.tile != 0) != tiles || (spp == 3 && predictor != PREDICTOR_HORIZONTAL)) continue;   // (3: planar color)
                const uint32_t ex = g.x, ey = g.y, h = tiles ? g.tile : g.rps == 0xFFFFFFFFu ? ey : g.rps, plane = tiles ? 9 : (ey + h - 1)/h, n = plane*spp;
                std::vector<uint16_t> px((size_t)ex*ey*z*spp);
                for(uint16_t& v : px) v = (uint16_t)(byteDist(rng)*257 + 3);
                std::vector<uint8_t> want(px.size()*2);
                std::memcpy(want.data(), px.data(), want.size());
                // (the first strip or tile, one in the middle, the last)
                for(const uint32_t at : {0u, n/2, n - 1}){
                    const uint32_t rows = tiles || at % plane != plane - 1 ? h : ey - (plane - 1)*h;   // (the image's rows in it)
                    if((e.whole && (at != n - 1 || rows == h)) || (e.end == ZipEnd::NoSum && !e.whole && rows == 1)) continue;   // (a strip of one row without a checksum is an error, as before)
                    const uint32_t percent2 = ex*2*ey/50, rest = e.rest < 0 ? percent2 - 1 - e.rest : e.rest;
                    const bool more = e.end >= ZipEnd::MoreStops;
                    const uint32_t beyond = (e.whole ? (h - rows)*ex*2 : 0) + (more ? rest : 0);
                    const bool unchecked = (h - rows)*50 > ey && beyond > percent2;
                    const int expected = more ? (unchecked ? 0 : -1) : e.end == ZipEnd::WrongSum && !unchecked ? -1 : 1;
                    const std::string cell = " y" + std::to_string(ey) + " rps" + std::to_string(g.rps) + " p" + std::to_string(predictor) + " z" + std::to_string(z) + (spp == 3 ? " planar" : "") + " at" + std::to_string(at);
                    step("deflate-ends", e.name, cell.c_str());
                    if(!writeEndedDeflate(ep, px, ex, ey, z, spp, g.rps, g.tile, predictor, e.whole, z - 1, at, e.end, rest)){ bad += cell + " not written"; continue; }
                    for(const bool flip : {false, true}) for(const int threads : {1, 4}){
                        const int got = readsAs(ep, want, ex, ey, z, spp, 2, -1, 0, flip, threads);
                        if(got != expected) bad += cell + (flip ? " flip" : "") + " t" + std::to_string(threads) + (got > 0 ? ": read" : got ? ": an error" : ": wrong values");
                    }
                    // (and by the calls that return the memory they made: none for a failed read)
                    void* r = readTiffParallelWrapperNoXYFlip(ep.c_str(), {});
                    if((!r ? -1 : std::memcmp(r, want.data(), want.size()) == 0) != expected) bad += cell + " wrapper";
                    free(r);
                    if(!tiles && scanlinesAs(ep, px, ex, ey, z, spp) != expected) bad += cell + " scanlines";
                }
            }
            if(bad.empty()) std::printf("PASS  %-14s %s: %s\n", "deflate-ends", tiles ? "tiles" : "strips", e.name);
            else { std::printf("FAIL  %-14s %s: %s (%s)\n", "deflate-ends", tiles ? "tiles" : "strips", e.name, bad.substr(0, 600).c_str()); failures++; }
        }
        std::remove(ep.c_str());
    }

    // ---- Unreadable and damaged files: report failure, never crash.
    {
        const std::string missing = dir + "/does_not_exist.tif";
        const std::string notTiff = dir + "/not_a_tiff.tif";
        if(FILE* f = std::fopen(notTiff.c_str(), "wb")){
            const char line[] = "this is not a tiff file\n";
            for(int i = 0; i < 100; i++) std::fwrite(line, 1, sizeof line - 1, f);
            std::fclose(f);
        }
        const std::string bad[] = {missing, notTiff};
        for(const std::string& p : bad){
            total++;
            const char* nm = (&p == &bad[0]) ? "missing" : "not-a-tiff";
            step(nm, "damaged", "metadata + reads");
            uint64_t* d = getImageSize(p.c_str());
            const bool ok = !d && getDataType(p.c_str()) == 0 && getImageSizeZ(p.c_str()) == 0
                            && !readTiffParallelWrapperNoXYFlip(p.c_str(), {})
                            && !readTiffParallelWrapper(p.c_str());
            free(d);
            if(ok) std::printf("PASS  %-14s damaged\n", nm);
            else { std::printf("FAIL  %-14s damaged  (expected NULL/0 everywhere)\n", nm); failures++; }
        }
        std::remove(notTiff.c_str());

        // A stack whose list of directories breaks off, as a copy that stopped or an acquisition that crashed leaves it, was
        // read as the slices up to there, or as one: now getTiffInfo says so (2, with those slices), the size calls and
        // reads of every slice fail, once saying why, and slice ranges in front of the break read as before
        {
            const uint64_t x = 40, y = 24, z = 20;
            std::vector<uint16_t> d(x*y*z);
            for(size_t i = 0; i < d.size(); i++) d[i] = (uint16_t)(i*7);
            const std::string p = dir + "/broken_off.tif", ij = dir + "/broken_ij.tif";
            enum How { Sound, CutBeforeDir, CutInLastLink, CutInPixels, CutInValues, LinkPastEnd, NoEntries, BadTags, NoOffsets, LastLinkToEnd, LastLinkInside, LastLinkToZeros };
            struct Broken { const char* what; const char* mode; How how; uint64_t dirs, left; };
            const Broken all[] = {
                {"whole, w", "w", Sound, z, z}, {"whole, wc", "wc", Sound, z, z},
                {"cut before directory 13", "wc", CutBeforeDir, 13, 13}, {"cut in the last link", "plain", CutInLastLink, z, z - 1},
                {"cut in the pixels of slice 13", "plain", CutInPixels, 14, 13}, {"cut in the pixels of slice 0", "plain", CutInPixels, 1, 0},
                {"cut in the last directory's strip sizes", "wc", CutInValues, z - 1, z - 1},
                {"link 12 past the end, w", "w", LinkPastEnd, 13, 13}, {"link 12 past the end, wc", "wc", LinkPastEnd, 13, 13},
                {"directory 8 of no entries", "wc", NoEntries, 8, 8}, {"directory 1 of no entries", "w", NoEntries, 1, 1},
                {"directory 8's tags damaged", "wc", BadTags, z, 8}, {"directory 5's tags damaged", "w", BadTags, z, 5},
                {"the last directory without strip offsets", "wc", NoOffsets, z - 1, z - 1},
                {"the last link at the file's end", "wc", LastLinkToEnd, z, z},
                // (whole but for a last link that leads elsewhere in the file: read as ever)
                {"the last link to directory 3", "wc", LastLinkInside, z, 3}, {"the last link to its own directory", "w", LastLinkInside, z, z - 1},
                {"the last link back to zeros", "plain", LastLinkToZeros, z, 0}};
            for(const Broken& b : all){
                total++;
                step("broken-off", "damaged", b.what);
                TiffInfo info;
                bool made = std::string(b.mode) == "plain" ? writePlainTiff(p, (const uint8_t*)d.data(), x, y, z, 1, 16)
                            : !writeTiffParallelWrapper(x, y, z, p.c_str(), d.data(), 16, 0, b.how == CutInValues ? 8 : 0, b.mode, false, "lzw", 1, 0);
                made = made && !getTiffInfo(p.c_str(), info) && info.offsets.size() == z;
                std::vector<uint8_t> f = readFileBytes(p);
                if(made && b.how != Sound){
                    const bool big = f[2] == 43;
                    auto get = [&](uint64_t at, int n){ uint64_t v = 0; while(n--) v = v << 8 | f[at + n]; return v; };
                    auto put = [&](uint64_t at, uint64_t v){ for(int i = 0; i < (big ? 8 : 4); i++) f[at + i] = (uint8_t)(v >> 8*i); };
                    auto link = [&](uint64_t k){ const uint64_t o = info.offsets[k]; return big ? o + 8 + get(o, 8)*20 : o + 2 + get(o, 2)*12; };
                    if(b.how == CutBeforeDir) f.resize(info.offsets[b.left] + 1);
                    if(b.how == CutInLastLink) f.resize(link(z - 1) + 2);
                    if(b.how == CutInPixels) f.resize(link(b.left) + 104);
                    if(b.how == CutInValues) f.pop_back();   // (those of a directory of several strips come after it)
                    if(b.how == LinkPastEnd) put(link(12), f.size() + 1000);
                    if(b.how == NoEntries) f[info.offsets[b.left]] = f[info.offsets[b.left] + 1] = 0;
                    if(b.how == LastLinkInside) put(link(z - 1), info.offsets[b.left]);
                    if(b.how == LastLinkToZeros) put(link(z - 1), 6);   // (in the header, of a list that starts at 8)
                    // (without the image's size, though the link is as it was)
                    if(b.how == BadTags) for(uint64_t o = info.offsets[b.left] + (big ? 8 : 2), i = 0; o < link(b.left); o += big ? 20 : 12, i++){ f[o] = (uint8_t)i; f[o + 1] = 0xFE; }
                    if(b.how == NoOffsets) for(uint64_t o = info.offsets[b.left] + (big ? 8 : 2); o < link(b.left); o += big ? 20 : 12) if(get(o, 2) == 273) f[o + 1] = 0xFE;
                    if(b.how == LastLinkToEnd) put(link(z - 1), f.size());
                    FILE* o = std::fopen(p.c_str(), "wb");
                    made = o && std::fwrite(f.data(), 1, f.size(), o) == f.size();
                    if(o) std::fclose(o);
                }
                // (inside: the list is whole, only one slice in it cannot be read)
                const bool whole = b.how == Sound || b.how >= LastLinkInside, inside = b.how == BadTags && b.dirs == z;
                TiffInfo got;
                const uint8_t rc = getTiffInfo(p.c_str(), got);
                uint64_t* dims = nullptr;
                void *a = nullptr, *m = nullptr;
                uint32_t n = 0;
                std::string text[4];
                const std::string to = dir + "/printed.txt";
                text[0] = printedBy(to, [&]{ n = getImageSizeZ(p.c_str()); });
                text[1] = printedBy(to, [&]{ dims = getImageSize(p.c_str()); });
                text[2] = printedBy(to, [&]{ a = readTiffParallelWrapperNoXYFlip(p.c_str(), {}); });
                text[3] = printedBy(to, [&]{ m = readTiffParallelWrapper(p.c_str(), {}); });
                bool said = true;
                const std::string only = !b.left ? "not even its first slice is whole." : "only its first " + (b.left == 1 ? std::string("slice") : std::to_string(b.left) + " slices") + " can be read.";
#ifndef _WIN32
                for(const std::string& t : text){
                    const size_t at = t.find(only);
                    said = said && (whole ? t.empty() : t.find("\"" + p + "\" is cut short or damaged: ") == 0 && at != std::string::npos && t.find(only, at + 1) == std::string::npos);
                }
                if(inside) said = text[0].empty() && text[1].empty() && text[2].find("cut short") == std::string::npos;
                else said = said && (whole || !b.left || text[2].find("{0, " + std::to_string(b.left) + "}") != std::string::npos);
#endif
                const uint64_t end = whole ? z : b.left;
                void* r = end ? readTiffParallelWrapperNoXYFlip(p.c_str(), {0, end}) : nullptr;
                void* one = end ? readTiffParallelWrapperNoXYFlip(p.c_str(), {end - 1}) : nullptr;
                void* past = readTiffParallelWrapperNoXYFlip(p.c_str(), {end});
                void* rest = inside ? readTiffParallelWrapperNoXYFlip(p.c_str(), {b.left + 1, z}) : nullptr;
                const bool ranges = !past && (!inside || (rest && !std::memcmp(rest, d.data() + (b.left + 1)*x*y, x*y*(z - b.left - 1)*2))) && (!end || (r && !std::memcmp(r, d.data(), x*y*end*2) && one && !std::memcmp(one, d.data() + (end - 1)*x*y, x*y*2)));
                const bool calls = whole ? rc == 0 && n == z && dims && dims[2] == z && a && m && !std::memcmp(a, d.data(), d.size()*2)
                                         : inside ? rc == 0 && n == z && dims && dims[2] == z && !a && !m : rc == 2 && n == 0 && !dims && !a && !m;
                const bool filled = got.z == (inside ? z : end) && got.directories == b.dirs && got.offsets.size() == b.dirs && got.x == x && got.y == y && got.bits == 16;
                if(made && said && ranges && calls && filled) std::printf("PASS  %-14s damaged  %s\n", "broken-off", b.what);
                else { std::printf("FAIL  %-14s damaged  %s  (made=%d rc=%d z=%llu calls=%d said=%d ranges=%d)\n", "broken-off", b.what, (int)made, (int)rc,
                                   (unsigned long long)got.z, (int)calls, (int)said, (int)ranges); failures++; }
                free(dims); free(a); free(m); free(r); free(one); free(past); free(rest);
            }
            // In both byte orders, classic and BigTIFF: a file whose space was made before its bytes were written, which
            // stopped within its last directory, and a whole stack whose last link leads to bytes that are no directory
            for(int k = 0; k < 8; k++){
                total++;
                const bool be = k & 1, big = k & 2, whole = k & 4;
                const uint64_t w = 16, h = 8, n = 5;
                const char* what = whole ? "bytes that are no directory behind it" : "zeros from within the last directory on";
                step("broken-off", "damaged", what);
                std::vector<uint8_t> f;
                auto put = [&](uint64_t v, int bytes){ for(int i = 0; i < bytes; i++) f.push_back((uint8_t)(v >> 8*(be ? bytes - 1 - i : i))); };
                auto at = [&](uint64_t place, uint64_t v){ const std::vector<uint8_t> all = f; f.clear(); put(v, big ? 8 : 4); const std::vector<uint8_t> b = f; f = all; std::copy(b.begin(), b.end(), f.begin() + place); };
                const int word = big ? 8 : 4;
                f = {(uint8_t)(be ? 'M' : 'I'), (uint8_t)(be ? 'M' : 'I')};
                if(big){ put(43, 2); put(8, 2); put(0, 2); } else put(42, 2);
                uint64_t link = f.size(), last = 0;
                put(0, word);
                for(uint64_t s = 0; s < n; s++){
                    const uint64_t pixels = f.size();
                    for(uint64_t i = 0; i < w*h; i++) put(d[s*w*h + i], 2);
                    at(link, last = f.size());
                    const uint64_t entries[8][2] = {{256, w}, {257, h}, {258, 16}, {259, 1}, {262, 1}, {273, pixels}, {278, h}, {279, w*h*2}};
                    put(8, big ? 8 : 2);
                    for(const auto &e : entries){ put(e[0], 2); put(4, 2); put(1, word); put(e[1], 4); if(big) put(0, 4); }
                    link = f.size();
                    put(0, word);
                }
                if(whole){ at(link, f.size()); put(5, big ? 8 : 2); for(int i = 0; i < 400; i++) f.push_back((uint8_t)(i*37 + 11)); }
                else std::fill(f.begin() + last + (big ? 8 + 3*20 : 2 + 3*12), f.end(), (uint8_t)0);
                FILE* o = std::fopen(p.c_str(), "wb");
                const bool made = o && std::fwrite(f.data(), 1, f.size(), o) == f.size();
                if(o) std::fclose(o);
                TiffInfo got;
                const uint8_t rc = getTiffInfo(p.c_str(), got);
                const uint64_t left = whole ? n : n - 1;
                void* a = readTiffParallelWrapperNoXYFlip(p.c_str(), {});
                void* r = readTiffParallelWrapperNoXYFlip(p.c_str(), {0, left});
                const bool good = made && rc == (whole ? 0 : 2) && got.z == left && r && !std::memcmp(r, d.data(), w*h*left*2)
                                  && (whole ? a && !std::memcmp(a, d.data(), w*h*n*2) : !a);
                std::printf("%s  %-14s damaged  %s, %s %s  (rc=%d z=%llu)\n", good ? "PASS" : "FAIL", "broken-off", what, big ? "BigTIFF" : "classic", be ? "big-endian" : "little-endian", (int)rc, (unsigned long long)got.z);
                failures += !good;
                free(a); free(r);
            }
            // An ImageJ stack's slices are not counted by its directories: one directory whose link leads nowhere, as in a
            // stack that ImageJ wrote with a directory a slice at the end and that lost those, reads as before
            total++;
            step("broken-off", "damaged", "imagej");
            bool made = writeImageJTiff(ij, (const uint8_t*)d.data(), x, y, z, 1, 16, false);
            FILE* o = std::fopen(ij.c_str(), "r+b");
            const uint8_t far[4] = {0, 0, 0, 0x7F};
            made = made && o && !std::fseek(o, 8 + 2 + 11*12, SEEK_SET) && std::fwrite(far, 1, 4, o) == 4;
            if(o) std::fclose(o);
            TiffInfo got;
            void* a = readTiffParallelWrapperNoXYFlip(ij.c_str(), {});
            if(made && !getTiffInfo(ij.c_str(), got) && got.imageJ && got.z == z && a && !std::memcmp(a, d.data(), d.size()*2))
                std::printf("PASS  %-14s damaged  an ImageJ stack's link\n", "broken-off");
            else { std::printf("FAIL  %-14s damaged  an ImageJ stack's link\n", "broken-off"); failures++; }
            free(a);
            std::remove(p.c_str());
            std::remove(ij.c_str());
        }

        // Damage one LZW strip of page 2: reading that page must fail cleanly in
        // both layouts and through the single-image path, and the undamaged
        // pages must still read correctly.
        total++;
        const uint64_t cx = 64, cy = 48, cz = 4;
        std::vector<uint16_t> vol(cx*cy*cz);
        std::mt19937 crng(97531u);
        for(auto& v16 : vol) v16 = (uint16_t)(crng() & 0xFFFF);
        const std::string cp = dir + "/corrupt_strip.tif";
        step("corrupt", "damaged", "write + damage page 2 strip 1");
        uint64_t off = 0, cnt = 0;
        bool ok = !writeTiffParallelWrapper(cx, cy, cz, cp.c_str(), vol.data(), 16, 0, 16, "w", false, "lzw", 1, 0)
                  && stripLocation(cp, 2, 1, &off, &cnt) && cnt > 64;
        if(ok){
            FILE* f = std::fopen(cp.c_str(), "r+b");
            std::vector<uint8_t> junk(std::min<uint64_t>(256, cnt/2), 0xFF);
            ok = f && std::fseek(f, (long)(off + cnt/4), SEEK_SET) == 0 && std::fwrite(junk.data(), 1, junk.size(), f) == junk.size();
            if(f) std::fclose(f);
        }
        step("corrupt", "damaged", "reads");
        void* r3 = ok ? readTiffParallelWrapperNoXYFlip(cp.c_str(), {}) : nullptr;
        void* rf = ok ? readTiffParallelWrapper(cp.c_str()) : nullptr;
        void* r2 = ok ? readTiffParallelWrapperNoXYFlip(cp.c_str(), {2, 3}) : nullptr;
        void* rg = ok ? readTiffParallelWrapperNoXYFlip(cp.c_str(), {0, 2}) : nullptr;
        const bool good = rg && std::memcmp(rg, vol.data(), 2*cx*cy*sizeof(uint16_t)) == 0;
        const bool pass = ok && !r3 && !rf && !r2 && good;
        free(r3); free(rf); free(r2); free(rg);
        std::remove(cp.c_str());
        if(pass) std::printf("PASS  %-14s damaged\n", "corrupt-strip");
        else { std::printf("FAIL  %-14s damaged  (setup=%d full=%d flip=%d page=%d undamaged=%d)\n", "corrupt-strip",
                           (int)ok, (int)!r3, (int)!rf, (int)!r2, (int)good); failures++; }

        // An ImageJ stack cut short, as an interrupted copy leaves it. Reading
        // past the end must fail instead of returning unread memory (or, past
        // 2 GB, retrying forever), while the complete slices still read.
        {
            total++;
            const uint64_t tx = 40, ty = 24, tz = 6, slice = tx*ty, sliceBytes = slice*2;
            std::vector<uint16_t> ij(slice*tz);
            for(uint64_t i = 0; i < ij.size(); i++) ij[i] = (uint16_t)((i*13 + 5) % 60000);
            const std::string tp = dir + "/truncated_imagej.tif";
            step("truncated-ij", "damaged", "write + cut half of the last slice");
            const bool setup = writeImageJTiff(tp, (const uint8_t*)ij.data(), tx, ty, tz, 1, 16, false)
                               && truncateFile(tp, sliceBytes/2);
            step("truncated-ij", "damaged", "reads");
            void* full  = setup ? readTiffParallelWrapperNoXYFlip(tp.c_str(), {}) : nullptr;
            void* fullF = setup ? readTiffParallelWrapper(tp.c_str()) : nullptr;
            void* tail  = setup ? readTiffParallelWrapperNoXYFlip(tp.c_str(), {4, 6}) : nullptr;
            void* head  = setup ? readTiffParallelWrapperNoXYFlip(tp.c_str(), {0, 5}) : nullptr;
            const bool complete = head && std::memcmp(head, ij.data(), 5*sliceBytes) == 0;
            const bool tpass = setup && !full && !fullF && !tail && complete;
            free(full); free(fullF); free(tail); free(head);
            std::remove(tp.c_str());
            if(tpass) std::printf("PASS  %-14s damaged\n", "truncated-ij");
            else { std::printf("FAIL  %-14s damaged  (setup=%d full=%d flip=%d tail=%d complete=%d)\n", "truncated-ij",
                               (int)setup, (int)!full, (int)!fullF, (int)!tail, (int)complete); failures++; }
        }

        // A single uncompressed image cut short, read with every thread and
        // with one (which used to take a raw-read path that ignored the error).
        {
            total++;
            const uint64_t px = 64, py = 48, imgBytes = px*py*2;
            std::vector<uint16_t> img(px*py);
            for(uint64_t i = 0; i < img.size(); i++) img[i] = (uint16_t)((i*29 + 11) % 65000);
            const std::string pp = dir + "/truncated_page.tif";
            step("truncated-2d", "damaged", "write + cut half of the image");
            const bool setup = writePlainTiff(pp, (const uint8_t*)img.data(), px, py, 1, 1, 16)
                               && truncateFile(pp, imgBytes/2);
            step("truncated-2d", "damaged", "reads, all threads and one");
            void* a  = setup ? readTiffParallelWrapperNoXYFlip(pp.c_str(), {}) : nullptr;
            void* af = setup ? readTiffParallelWrapper(pp.c_str()) : nullptr;
            const int prevThreads = omp_get_max_threads();
            omp_set_num_threads(1);
            void* b  = setup ? readTiffParallelWrapperNoXYFlip(pp.c_str(), {}) : nullptr;
            void* bf = setup ? readTiffParallelWrapper(pp.c_str()) : nullptr;
            omp_set_num_threads(prevThreads);
            const bool ppass = setup && !a && !af && !b && !bf;
            free(a); free(af); free(b); free(bf);
            std::remove(pp.c_str());
            if(ppass) std::printf("PASS  %-14s damaged\n", "truncated-2d");
            else { std::printf("FAIL  %-14s damaged  (setup=%d all=%d allFlip=%d one=%d oneFlip=%d)\n", "truncated-2d",
                               (int)setup, (int)!a, (int)!af, (int)!b, (int)!bf); failures++; }
        }

        // ImageJ stacks whose data cannot be in the file, where the end of the data asked for overflowed 64 bits in
        // the ImageJ reader's check and wrapped to a place inside the file: each read must fail, say that the file
        // "ends before its image data does" (not checked on Windows) and leave its output as it was. A BigTIFF
        // stack with its data at 2^64 less two slices (slices 2 and 3 wrapped to offsets 16 and 16 + a slice, the
        // header, which was read as slice 2), a classic stack with its data at 4 GB, the ImageJ reader's own entry
        // point asked for slice 2^52 - 1 of 4096-byte slices (its end wrapped to 0 and the slice was read from 4 KB
        // before the data), images= counts whose bytes do not fit in 64 bits (2^52 + 1 slices of 4 KB, whose
        // bytes wrapped to one slice's, so that a read of the stack wrote five slices past its output, and -1),
        // and one whose bytes fit in 64 bits but not in the file (2^40 slices, whose 4 PB were allocated first);
        // the slices of those that are in the file still read.
        {
            const uint64_t cx = 32, cy = 64, cz = 6, slice = cx*cy*2;
            std::vector<uint16_t> cd(cx*cy*cz);
            for(uint64_t i = 0; i < cd.size(); i++) cd[i] = (uint16_t)((i*37 + 3) % 65000 + 1);
            // (count: the images= count getTiffInfo and imageJImGetZ must parse, as an unsigned 64-bit number on every
            // platform: with strtol, whose long is 32 bits on Windows, 2^52 + 1 and 2^40 were held to 2^31 - 1 there,
            // and 2^64 - 1 is held to LONG_MAX/LLONG_MAX by strtol or strtoll on every platform (2^63 - 1, or 2^31 - 1
            // for strtol on Windows))
            struct Crafted { const char* name; bool big; const char* images; uint64_t offset; uint64_t pad; uint64_t count; };
            const Crafted crafted[] = {
                {"ij-big-2^64", true, "6", 0ull - 2*slice + 16, 0, 6},
                {"ij-at-4GB", false, "6", 0xFFFFF000ull, 0, 6},
                {"ij-start-wrap", false, "6", 0, 2*slice, 6},
                {"ij-images-wrap", false, "4503599627370497", 0, 0, 4503599627370497ull},
                {"ij-images-neg", false, "-1", 0, 0, ~0ull},
                {"ij-images-big", false, "1099511627776", 0, 0, 1099511627776ull},
                {"ij-images-max", false, "18446744073709551615", 0, 0, 18446744073709551615ull},
            };
            const std::string want = "ends before its image data does";
            for(const Crafted& c : crafted){
                total++;
                const std::string cp = dir + "/crafted_" + std::string(c.name).substr(3) + ".tif";
                step(c.name, "damaged", "write");
                const bool setup = writeImageJCrafted(cp, cd.data(), cx, cy, cz, c.big, c.images, c.offset, c.pad);
                TiffInfo info;
                const bool ij = setup && !getTiffInfo(cp.c_str(), info) && info.imageJ;
                std::string bad;
                // (each read: whether it failed and printed want, and left out as it was)
                auto refused = [&](const char* what, const std::function<bool(void*)>& read, uint64_t bytes){
                    std::vector<uint8_t> out(bytes, 0xAB);
                    bool ok = false;
                    const std::string said = printedBy(dir + "/crafted_said.txt", [&]{ ok = read(out.data()); });
                    bool kept = true;
                    for(uint8_t b : out) kept = kept && b == 0xAB;
#ifndef _WIN32
                    const bool told = said.find(want) != std::string::npos;
#else
                    const bool told = true;
#endif
                    if(ok || !told || !kept) bad += std::string(" ") + what + (ok ? ":read" : !told ? ":unsaid" : ":written");
                };
                // (the library's entry points; a read into out fails when it returns NULL)
                auto viaInfo = [&](std::vector<uint64_t> zr, uint8_t flip){
                    return [&, zr, flip](void* o){ return readTiffParallelInfo(cp.c_str(), info, o, flip, zr) != nullptr; };
                };
                auto alloc = [&](std::vector<uint64_t> zr, uint8_t flip){
                    return [&, zr, flip](void*){
                        void* r = flip ? readTiffParallelWrapper(cp.c_str(), zr) : readTiffParallelWrapperNoXYFlip(cp.c_str(), zr);
                        free(r);
                        return r != nullptr;
                    };
                };
                step(c.name, "damaged", "images= count");
                if(ij && (info.imageJImages != c.count || info.z != c.count || imageJImGetZ(cp.c_str()) != c.count))
                    bad += " count:" + std::to_string(info.imageJImages) + "/" + std::to_string(imageJImGetZ(cp.c_str()));
                step(c.name, "damaged", "reads");
                bool inFile = true;
                if(!ij) bad += " setup";
                else if(!std::strcmp(c.name, "ij-start-wrap")){
                    refused("slice 2^52-1", [&](void* o){ return !readTiffParallelImageJ(cx, cy, 1, cp.c_str(), o, 16, ((uint64_t)1 << 52) - 1, cy, 0); }, slice);
                    refused("slice 2^52-1 flip", [&](void* o){ return !readTiffParallelImageJ(cx, cy, 1, cp.c_str(), o, 16, ((uint64_t)1 << 52) - 1, cy, 1); }, slice);
                    // (the stack itself is whole)
                    std::vector<uint16_t> back(cx*cy*cz);
                    inFile = readTiffParallelInfo(cp.c_str(), info, back.data(), 0, {}) && back == cd;
                }
                else if(c.offset){
                    refused("[2,3)", viaInfo({2, 3}, 0), slice);
                    refused("[1,2)", viaInfo({1, 2}, 0), slice);
                    refused("[2,3) flip", viaInfo({2, 3}, 1), slice);
                    refused("all", viaInfo({}, 0), cz*slice);
                    refused("all allocated", alloc({}, 0), 0);
                    refused("all allocated flip", alloc({}, 1), 0);
                    refused("[2,4) allocated", alloc({2, 4}, 0), 0);
                }
                else{
                    // (the stack's bytes, which the allocating reads need, do not fit in 64 bits; the slices past the
                    // data, its 6th of them, do not fit in the file; and the data's slices read)
                    refused("all allocated", alloc({}, 0), 0);
                    refused("all allocated flip", alloc({}, 1), 0);
                    // (readTiffParallelInfo's own check, before it allocates: given a file that is not there, the
                    // reader, had it been called, would say that it cannot be opened. Bytes that do not fit in 64
                    // bits need no file; the 2^40 slices of ij-images-big, whose 2^52 bytes do, are refused by the
                    // file's size, and failed without a word when their allocation failed)
                    if(info.z > ((uint64_t)1 << 52)){
                        const std::string missing = dir + "/crafted_not_there.tif";
                        refused("own check", [&](void*){ void* r = readTiffParallelInfo(missing.c_str(), info, nullptr, 0, {}); free(r); return r != nullptr; }, 0);
                    }
                    // (the ImageJ reader given the stack's count, into an output of the 6 slices there are: its end
                    // check wrapped for 2^52 + 1, and the slices in the file were read into it before the 7th failed,
                    // as the allocating reads above wrote them past the one slice they allocated)
                    if(info.z > cz && info.z <= ((uint64_t)1 << 62))
                        refused("ImageJ reader", [&](void* o){ return !readTiffParallelImageJ(cx, cy, info.z, cp.c_str(), o, 16, 0, cy, 0); }, cz*slice);
                    refused("[6,7)", viaInfo({6, 7}, 0), slice);
                    refused("[5,7) allocated", alloc({5, 7}, 0), 0);
                    std::vector<uint16_t> back(cx*cy*cz);
                    inFile = readTiffParallelInfo(cp.c_str(), info, back.data(), 0, {0, cz}) && back == cd;
                }
                if(!inFile) bad += " data-not-read";
                std::remove(cp.c_str());
                if(bad.empty()) std::printf("PASS  %-14s damaged\n", c.name);
                else { std::printf("FAIL  %-14s damaged  (%s)\n", c.name, bad.c_str() + 1); failures++; }
            }
        }

        // An ImageJ stack replaced, between the read of its size (getTiffInfo) and the read itself, by one of the same
        // size with another number of samples per pixel: the ImageJ reader checks the file's samples against those the
        // output was sized for, so each read fails, says so (not checked on Windows) and leaves its output as it was
        // (3 samples where the output had room for 1 were read 3 times past it), both ways, in both layouts; the
        // stack it was replaced by still reads with its own size
        {
            const uint64_t sx = 24, sy = 40, sz = 5;
            for(const uint64_t from : {(uint64_t)1, (uint64_t)3}){
                total++;
                const uint64_t to = from == 1 ? 3 : 1;
                const std::string name = "ij-samples-" + std::to_string(from) + "to" + std::to_string(to);
                const std::string sp = dir + "/crafted_samples.tif";
                step(name.c_str(), "damaged", "write, size, replace");
                std::vector<uint16_t> a(sx*sy*sz*from), b(sx*sy*sz*to);
                for(uint64_t i = 0; i < a.size(); i++) a[i] = (uint16_t)(i*7 + 1);
                for(uint64_t i = 0; i < b.size(); i++) b[i] = (uint16_t)(i*11 + 2);
                TiffInfo before, after;
                const bool setup = writeImageJTiff(sp, (const uint8_t*)a.data(), sx, sy, sz, from, 16, false) &&
                                   !getTiffInfo(sp.c_str(), before) && before.imageJ && before.samples == from &&
                                   writeImageJTiff(sp, (const uint8_t*)b.data(), sx, sy, sz, to, 16, true) &&
                                   !getTiffInfo(sp.c_str(), after) && after.imageJ && after.samples == to;
                std::string bad = setup ? "" : " setup";
                const std::string want = "has " + std::to_string(to) + " samples per pixel, not the " + std::to_string(from) +
                                         " it had when its size was read";
                // (room for the larger of the two stacks, all of it checked)
                const uint64_t room = sx*sy*sz*3*2;
                for(uint8_t flip = 0; setup && flip < 2; flip++)
                    for(const std::vector<uint64_t>& zr : {std::vector<uint64_t>{}, std::vector<uint64_t>{1, 3}}){
                        std::vector<uint8_t> out(room, 0xAB);
                        bool read = false;
                        const std::string said = printedBy(dir + "/crafted_said.txt", [&]{
                            read = readTiffParallelInfo(sp.c_str(), before, out.data(), flip, zr) != nullptr; });
#ifndef _WIN32
                        const bool told = said.find(want) != std::string::npos;
#else
                        const bool told = true;
#endif
                        const bool kept = std::all_of(out.begin(), out.end(), [](uint8_t v){ return v == 0xAB; });
                        if(read || !told || !kept)
                            bad += std::string(" ") + (flip ? "flip" : "C") + (zr.empty() ? "/all" : "/range") +
                                   (read ? ":read" : !told ? ":unsaid" : ":written");
                    }
                if(setup){
                    std::vector<uint16_t> back(b.size());
                    if(!readTiffParallelInfo(sp.c_str(), after, back.data(), 0, {}) || back != b) bad += " own-size";
                }
                std::remove(sp.c_str());
                if(bad.empty()) std::printf("PASS  %-14s damaged\n", name.c_str());
                else { std::printf("FAIL  %-14s damaged  (%s)\n", name.c_str(), bad.c_str() + 1); failures++; }
            }
        }

        // A file that is not an ImageJ stack whose bytes do not fit in 64 bits (2^64, which wrapped to 0, so that its
        // output was malloc(0)): the allocating reads fail, saying so (not checked on Windows)
        {
            total++;
            const std::string hp = dir + "/crafted_huge.tif";
            step("huge-2^64", "damaged", "write + reads");
            TiffInfo hinfo;
            const bool setup = writeHugeTiff(hp) && !getTiffInfo(hp.c_str(), hinfo) && !hinfo.imageJ && hinfo.x == (1ull << 31) &&
                               hinfo.samples == 1024;
            std::string bad = setup ? "" : " setup";
            const char* want = "is 2147483648 x 1048576 x 1 pixels, more bytes than memory can hold";
            for(int k = 0; setup && k < 3; k++){
                void* r = nullptr;
                const std::string said = printedBy(dir + "/crafted_said.txt", [&]{
                    r = k == 0 ? readTiffParallelWrapperNoXYFlip(hp.c_str(), {}) : k == 1 ? readTiffParallelWrapper(hp.c_str(), {})
                                                                                   : readTiffParallelInfo(hp.c_str(), hinfo, nullptr, 0, {0, 1}); });
                free(r);
#ifndef _WIN32
                const bool told = said.find(want) != std::string::npos;
#else
                const bool told = true;
#endif
                if(r || !told) bad += std::string(" ") + (k == 0 ? "noflip" : k == 1 ? "flip" : "info") + (r ? ":read" : ":unsaid");
            }
            std::remove(hp.c_str());
            if(bad.empty()) std::printf("PASS  %-14s damaged\n", "huge-2^64");
            else { std::printf("FAIL  %-14s damaged  (%s)\n", "huge-2^64", bad.c_str() + 1); failures++; }
        }
    }

#ifndef _WIN32
    // ---- The file a write is writing is open close-on-exec, so that a program another thread starts (fork and exec,
    // posix_spawn, subprocess) does not inherit it, holding it open (and on NFS its data unsent) after the write.
    // A thread watches every descriptor of the process while 64 MB are written with LZW on one thread, finds the
    // one open on the file (same device and inode) and reads its flags; the write is repeated, up to 5 times,
    // until the file has been seen open.
    {
        total++;
        step("cloexec", "write", "watch the writer's descriptor");
        const uint64_t cx = 1024, cy = 1024, cz = 32;
        std::vector<uint16_t> src(cx*cy*cz);
        uint64_t st = 0xC10E5EC;
        for(uint16_t& v : src){ st = st*6364136223846793005ull + 1442695040888963407ull; v = (uint16_t)(st >> 52); }
        const std::string path = dir + "/cloexec.tif";
        const int prevThreads = omp_get_max_threads();
        omp_set_num_threads(1);
        int seen = 0, inherited = 0, wrote = 0;
        for(int attempt = 0; attempt < 5 && !seen; attempt++){
            std::remove(path.c_str());
            std::atomic<bool> done{false};
            std::thread watch([&]{
                while(!done.load()){
                    struct stat f;
                    if(stat(path.c_str(), &f) != 0) continue;
                    for(int fd = 3; fd < 1024; fd++){
                        struct stat d, again;
                        if(fstat(fd, &d) != 0 || d.st_dev != f.st_dev || d.st_ino != f.st_ino) continue;
                        const int flags = fcntl(fd, F_GETFD);
                        // (still that file: the descriptor was not closed and reused in between)
                        if(flags < 0 || fstat(fd, &again) != 0 || again.st_dev != f.st_dev || again.st_ino != f.st_ino) continue;
                        seen++;
                        if(!(flags & FD_CLOEXEC)) inherited++;
                    }
                }
            });
            wrote += !writeTiffParallelWrapper(cx, cy, cz, path.c_str(), src.data(), 16, 0, 0, "w", false, "lzw", 1, 0);
            done = true;
            watch.join();
        }
        omp_set_num_threads(prevThreads);
        std::remove(path.c_str());
        if(seen && !inherited && wrote) std::printf("PASS  %-14s close-on-exec\n", "cloexec");
        else { std::printf("FAIL  %-14s close-on-exec  (seen=%d without=%d writes=%d)\n", "cloexec", seen, inherited, wrote); failures++; }
    }

    // ---- A child made by fork() reads and writes on the thread that forked, with the threads set for that
    // thread (omp_set_num_threads, as the bindings' num_threads does). This thread reads with 4 threads first, so
    // that GCC's OpenMP keeps a team for it, whose threads the child does not have: there a parallel region of
    // more than one thread waited for them forever, so the library runs the forking thread's regions of more than
    // one thread on a thread of the child's, which takes the caller's setting on (src/forksafety.h). Each child
    // writes (the writer's region), reads the stack back (the 3D reader's), one slice (the 2D reader's), and
    // reads through the older entry points; it is killed after 120 s if it hangs. On Linux its threads are
    // counted: one at its start; after the write the forking thread, the child's thread for regions and the
    // rest of the producers' team (one fewer than the threads when they fill every CPU); after the reads the
    // forking thread, the child's thread and the rest of its team. With one thread everything stays on the
    // forking thread, which starts none; with CPPTIFF_FORK_DIRECT=0 its regions of one thread take the child's
    // thread too. The last child ends through exit(), which ends the child's thread with the library.
    {
        const uint64_t fx = 96, fy = 80, fz = 12, fn = fx*fy*fz;
        std::vector<uint16_t> fd(fn);
        for(uint64_t i = 0; i < fn; i++) fd[i] = (uint16_t)((i*31 + i/97) % 60000);
        const std::string fp = dir + "/fork_parent.tif";
        const int prevThreads = omp_get_max_threads();
        omp_set_num_threads(4);
        step("fork", "lzw", "write and read with 4 threads before the forks");
        bool setup = !writeTiffParallelWrapper(fx, fy, fz, fp.c_str(), fd.data(), 16, 0, 0, "w", false, "lzw", 1, 0);
        void* first = setup ? readTiffParallelWrapperNoXYFlip(fp.c_str(), {}) : nullptr;
        setup = first && std::memcmp(first, fd.data(), fn*2) == 0;
        free(first);
        auto threadsNow = []{
            int k = 0;
#ifdef __linux__
            if(DIR* d = opendir("/proc/self/task")){
                while(const dirent* e = readdir(d)) if(e->d_name[0] != '.') k++;
                closedir(d);
            }
#endif
            return k;
        };
        // (the count once it is want, read again every 1 ms for up to 2 s: a thread a call joined just before it
        // returned, as the writer's std::async thread, can still be listed in /proc/self/task for a moment, since
        // pthread_join returns once the kernel has cleared the thread's id, before the thread is taken off the
        // process's list; a count that stays wrong is returned as it is)
        auto threadsSettled = [&](int want){
            int k = threadsNow();
            for(int i = 0; i < 2000 && k != want; i++){
                usleep(1000);
                k = threadsNow();
            }
            return k;
        };
        struct ForkCase { int threads; bool direct, viaExit; };
        const ForkCase forkCases[] = {{1, true, false}, {2, true, false}, {3, true, false}, {1, false, false}, {3, true, true}};
        for(const ForkCase& fc : forkCases){
            total++;
            char what[96];
            std::snprintf(what, sizeof what, "%d thread%s%s%s", fc.threads, fc.threads == 1 ? "" : "s",
                          fc.direct ? "" : ", CPPTIFF_FORK_DIRECT=0", fc.viaExit ? ", ending through exit()" : "");
            step("fork", "zstd", what);
            std::fflush(stdout);
            std::fflush(stderr);
            const pid_t pid = fork();
            if(pid == 0){
                int code = 9;
                alarm(120);
                if(fc.direct) unsetenv("CPPTIFF_FORK_DIRECT");
                else setenv("CPPTIFF_FORK_DIRECT", "0", 1);
                // (a region of one thread takes the child's thread only with CPPTIFF_FORK_DIRECT=0; a write of
                // one thread runs no region)
                const int producers = fc.threads >= omp_get_num_procs() ? std::max(1, fc.threads - 1) : fc.threads;
                const int wantWrite = fc.threads == 1 ? 1 : 1 + producers;
                const int wantRead = fc.threads == 1 ? (fc.direct ? 1 : 2) : 1 + fc.threads;
                const int atStart = threadsSettled(1);
                omp_set_num_threads(fc.threads);
                const std::string cp = dir + "/fork_child.tif";
                const uint8_t wc = writeTiffParallelWrapper(fx, fy, fz, cp.c_str(), fd.data(), 16, 0, 0, "w", false, "zstd", 1, 0);
                const int afterWrite = threadsSettled(wantWrite);
                void* all = readTiffParallelWrapperNoXYFlip(cp.c_str(), {});
                const int afterRead = threadsSettled(wantRead);
                void* one = readTiffParallelWrapperNoXYFlip(cp.c_str(), {5});
                void* flip = readTiffParallelWrapper(cp.c_str(), {});
                const std::vector<uint8_t> wantFlip = flipped((const uint8_t*)fd.data(), fx, fy, fz, 1, 2);
                // (the older entry points: the 3D and 2D readers called directly, and the row-major writer)
                std::vector<uint16_t> old3(fn), old2(fx*fy);
                TiffInfo info;
                const bool known = !getTiffInfo(cp.c_str(), info);
                const uint8_t r3 = known ? readTiffParallel(fx, fy, fz, cp.c_str(), old3.data(), 16, 0, info.stripSize, 0) : 1;
                const uint8_t r2 = known ? readTiffParallel2D(fx, fy, 1, cp.c_str(), old2.data(), 16, 7, info.stripSize, 0) : 1;
                const uint8_t w2 = writeTiffParallel(fx, fy, fz, cp.c_str(), fd.data(), NULL, 16, 0, 0, "w", false, "lzw", 1, 0);
                void* again = readTiffParallelWrapperNoXYFlip(cp.c_str(), {});
                const int atEnd = threadsSettled(wantRead);
                const bool data = all && one && flip && again && !r3 && !r2 && !w2
                                  && std::memcmp(all, fd.data(), fn*2) == 0 && std::memcmp(one, fd.data() + 5*fx*fy, fx*fy*2) == 0
                                  && std::memcmp(flip, wantFlip.data(), wantFlip.size()) == 0
                                  && old3 == fd && std::memcmp(old2.data(), fd.data() + 7*fx*fy, fx*fy*2) == 0
                                  && std::memcmp(again, fd.data(), fn*2) == 0;
                code = wc ? 2 : !data ? 1 : 0;
#ifdef __linux__
                if(!code) code = atStart != 1 ? 5 : afterWrite != wantWrite ? 4 : afterRead != wantRead || atEnd != wantRead ? 3 : 0;
#endif
                if(code) std::fprintf(stderr, "    child (%s): write rc %d, data %d; %d threads at its start, %d after the write, %d after the read, %d at its end (1, %d, %d and %d expected)\n",
                                      what, (int)wc, (int)data, atStart, afterWrite, afterRead, atEnd, wantWrite, wantRead, wantRead);
                free(all); free(one); free(flip); free(again);
                std::remove(cp.c_str());
                std::fflush(stderr);
                if(fc.viaExit) std::exit(code);
                _exit(code);
            }
            int status = 0;
            const bool ok = setup && pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
            if(ok) std::printf("PASS  %-14s a forked child reads and writes with %s\n", "fork", what);
            else { std::printf("FAIL  %-14s a forked child reads and writes with %s  (setup=%d, child's status %d)\n", "fork", what, (int)setup, status); failures++; }
        }
        omp_set_num_threads(prevThreads);
        std::remove(fp.c_str());
    }
#endif

    // ---- What libtiff opens but the readers would read wrong, without an error: an error that names the directory and says
    // what it holds, for every read that holds that directory; the other slices still read. (They gave the bytes of the
    // compressed data's layout, samples left unwritten, the file's header or a neighbour's values.)
    {
        const uint64_t ux = 40, uy = 32, uz = 7;
        struct Odd { const char* name; uint64_t spp, bits; uint16_t tag, to; int type; uint64_t value; int64_t k; int tiled; const char* says; uint64_t bad = 3; };
        const Odd odd[] = {      // (tiled: 0 strips, 1 tiles, -1 both; says: null where the file reads right; bad: the odd directory)
            {"complex",       1, 32, TIFFTAG_SAMPLEFORMAT, TIFFTAG_SAMPLEFORMAT, 3, SAMPLEFORMAT_COMPLEXINT, -1, -1, "complex samples"},
            {"other type",    1, 16, TIFFTAG_SAMPLEFORMAT, TIFFTAG_SAMPLEFORMAT, 3, SAMPLEFORMAT_IEEEFP, -1, -1, "samples of another type"},
            {"subsampled",    3,  8, TIFFTAG_PHOTOMETRIC, TIFFTAG_PHOTOMETRIC, 3, PHOTOMETRIC_YCBCR, -1, -1, "subsampled chroma"},
            // (the others' tiles were read by the size of the first's, half of theirs)
            {"subsampled first", 3, 8, TIFFTAG_PHOTOMETRIC, TIFFTAG_PHOTOMETRIC, 3, PHOTOMETRIC_YCBCR, -1, -1, "subsampled chroma", 0},
            {"ImageDepth",    1, 16, TIFFTAG_SAMPLEFORMAT, TIFFTAG_IMAGEDEPTH, 4, 2, -1, -1, "a volume (ImageDepth"},
            {"TileDepth",     1, 16, TIFFTAG_SAMPLEFORMAT, TIFFTAG_TILEDEPTH, 4, 2, -1, 1, "a volume (TileDepth"},
            {"PixarLog",      1, 16, TIFFTAG_COMPRESSION, TIFFTAG_COMPRESSION, 3, COMPRESSION_PIXARLOG, -1, 1, "PixarLog tiles"},
            {"no offsets",    1, 16, TIFFTAG_STRIPOFFSETS, 65000, 0, 0, -1, 0, "cannot be read"},
            {"no offsets",    1, 16, TIFFTAG_TILEOFFSETS, 65000, 0, 0, -1, 1, "cannot be read"},
            {"offset 0",      1, 16, TIFFTAG_STRIPOFFSETS, TIFFTAG_STRIPOFFSETS, 0, 0, 2, 0, "never written"},
            {"offset 0",      1, 16, TIFFTAG_TILEOFFSETS, TIFFTAG_TILEOFFSETS, 0, 0, 2, 1, "never written"},
            {"short count",   1, 16, TIFFTAG_STRIPBYTECOUNTS, TIFFTAG_STRIPBYTECOUNTS, 0, 100, 2, 0, nullptr}};
        const std::string path = dir + "/odd.tif";
        for(const Odd& o : odd) for(const bool tiled : {false, true}) for(const uint16_t comp : {(uint16_t)COMPRESSION_NONE, (uint16_t)COMPRESSION_LZW}){
            if(o.tiled >= 0 && tiled != (o.tiled == 1)) continue;
            const uint64_t bad = o.bad;
            const bool pixar = std::strcmp(o.name, "PixarLog") == 0;
            if((pixar || !o.says) && comp != COMPRESSION_NONE) continue;
            total++;
            char what[96];
            std::snprintf(what, sizeof what, "%s, %s, %s", o.name, tiled ? "tiles" : "strips", pixar ? "pixarlog" : comp == COMPRESSION_NONE ? "none" : "lzw");
            step("odd directory", what, "write, damage and read");
            const uint64_t es = o.bits/8, n = ux*uy*uz*o.spp;
            std::vector<uint8_t> data(n*es);
            for(uint64_t i = 0; i < data.size(); i++) data[i] = (uint8_t)((i*37 + i/211) % (es == 2 && i % 2 ? 7 : 251));
            bool ok = writeLibtiff(path, data.data(), ux, uy, uz, o.spp, o.bits, SAMPLEFORMAT_UINT, pixar ? (uint16_t)COMPRESSION_ADOBE_DEFLATE : comp,
                                   8, tiled ? 16 : 0, false) &&
                      patchTag(path, bad, o.tag, o.to, o.type, o.value, o.k);
            std::string why;
            if(!ok) why = "no file";
            for(const bool flip : {false, true}) for(const int threads : {1, 4}){
                const int64_t ranges[][2] = {{-1, -1}, {3, 4}, {2, 5}, {0, 3}, {4, 7}, {5, 6}};
                for(const auto& r : ranges){
                    const bool inRange = r[0] < 0 || (r[0] <= (int64_t)bad && (int64_t)bad < r[1]), holds = o.says && inRange;
                    const int got = ok ? readsAs(path, data, ux, uy, uz, o.spp, es, r[0], r[1], flip, threads) : 1;
                    // (the short count: right, or an error where wrongCountsRead is false)
                    if(got != (holds ? -1 : 1) && !(got < 0 && inRange && !o.says && !wrongCountsRead) && why.empty())
                        why = "slices " + std::to_string(r[0]) + " to " + std::to_string(r[1]) + ", " + std::to_string(threads) + " threads: " + (got < 0 ? "an error" : got ? "read right" : "WRONG VALUES");
                }
                if(!tiled && o.says){     // (by scanlines)
                    std::vector<uint8_t> out(3*ux*uy*o.spp*es);
                    if(ok && why.empty() && (!readTiffParallelBak(ux, uy, 3, path.c_str(), out.data(), o.bits, bad ? bad - 1 : 0, flip) ||
                                             !readTiffParallel2DBak(ux, uy, 1, path.c_str(), out.data(), o.bits, bad, flip))) why = "read by scanlines";
                }
            }
            TiffInfo info;
            std::string text;
            if(ok && !getTiffInfo(path.c_str(), info)){
                const bool told = readTiffRefusal(path.c_str(), info, text);
                if(why.empty() && told != (o.says != nullptr)) why = "the reason: \"" + text + "\"";
                if(why.empty() && told && (text.find("Directory " + std::to_string(bad) + " ") != 0 || text.find(o.says) == std::string::npos)) why = "the reason: \"" + text + "\"";
                if(why.empty() && readTiffRefusal(path.c_str(), info, text, {4, 7})) why = "a reason for slices that read";
            }
            if(why.empty()) std::printf("PASS  %-14s %s\n", "odd directory", what);
            else { std::printf("FAIL  %-14s %s: %s\n", "odd directory", what, why.c_str()); failures++; }
        }
        // ImageJ's description on a file whose strips its reader, which reads from the first strip on, would read wrong: one
        // image is read by its strips, a stack of several, whose other slices have none, fails; wrong byte counts matter to
        // neither
        for(const int images : {1, 4}) for(const char* fault : {"none", "FillOrder 2", "strips stored apart", "offset 0", "wrong byte counts"}){
            total++;
            char what[96];
            std::snprintf(what, sizeof what, "%d image%s, %s", images, images == 1 ? "" : "s", fault);
            step("odd ImageJ", what, "write, damage and read");
            std::vector<uint8_t> data(ux*uy*2);
            for(uint64_t i = 0; i < data.size(); i++) data[i] = (uint8_t)((i*37 + i/211) % 251);
            const std::string desc = "ImageJ=1.53t\nimages=" + std::to_string(images) + "\nslices=" + std::to_string(images) + "\n";
            const bool fill = fault[0] == 'F', apart = fault[0] == 's', zero = fault[0] == 'o', counts = fault[0] == 'w';
            bool ok = writeLibtiff(path, data.data(), ux, uy, 1, 1, 16, SAMPLEFORMAT_UINT, COMPRESSION_NONE, 8, 0, false, false, PREDICTOR_NONE,
                                   fill ? FILLORDER_LSB2MSB : FILLORDER_MSB2LSB, 0, desc.c_str());
            uint64_t at1 = 0, at2 = 0, cnt = 0;
            ok = ok && stripLocation(path, 0, 1, &at1, &cnt) && stripLocation(path, 0, 2, &at2, &cnt);
            if(apart){                    // (strips 1 and 2 change places: so do their rows)
                ok = ok && patchTag(path, 0, TIFFTAG_STRIPOFFSETS, TIFFTAG_STRIPOFFSETS, 0, at2, 1) && patchTag(path, 0, TIFFTAG_STRIPOFFSETS, TIFFTAG_STRIPOFFSETS, 0, at1, 2);
                std::swap_ranges(data.begin() + 8*ux*2, data.begin() + 16*ux*2, data.begin() + 16*ux*2);
            }
            if(zero) ok = ok && patchTag(path, 0, TIFFTAG_STRIPOFFSETS, TIFFTAG_STRIPOFFSETS, 0, 0, 2);
            if(counts) ok = ok && patchTag(path, 0, TIFFTAG_STRIPBYTECOUNTS, TIFFTAG_STRIPBYTECOUNTS, 0, 100, 2);
            if(images > 1){               // (room for the other slices, whose values are not compared)
                FILE* f = std::fopen(path.c_str(), "ab");
                const std::vector<uint8_t> more(images*data.size());
                ok = f && std::fwrite(more.data(), 1, more.size(), f) == more.size() && ok;
                if(f) std::fclose(f);
            }
            const bool reads = images == 1 ? !zero : !(fill || apart || zero);
            std::string why;
            for(const bool flip : {false, true}) for(const int threads : {1, 4}){
                int got = 0;
                if(ok && images == 1) got = readsAs(path, data, ux, uy, 1, 1, 2, -1, -1, flip, threads);
                else if(ok){
                    TiffInfo info;
                    std::vector<uint8_t> out(images*data.size());
                    omp_set_num_threads(threads);
                    const bool read = !getTiffInfo(path.c_str(), info) && info.z == (uint64_t)images && readTiffParallelInfo(path.c_str(), info, out.data(), flip);
                    omp_set_num_threads(omp_get_num_procs());
                    got = !read ? -1 : flip || !std::memcmp(out.data(), data.data(), data.size());
                    std::string text;
                    if(!read && !readTiffRefusal(path.c_str(), info, text)) got = 0;
                }
                if(got != (reads ? 1 : -1) && why.empty()) why = got < 0 ? "an error" : got ? "read" : "WRONG VALUES or no file";
            }
            if(why.empty()) std::printf("PASS  %-14s %s\n", "odd ImageJ", what);
            else { std::printf("FAIL  %-14s %s: %s\n", "odd ImageJ", what, why.c_str()); failures++; }
        }
        std::remove(path.c_str());
    }

    // ---- A late slice read by a call that is not told where its directory starts (readTiffParallel2D: findDirectory) ----
    // Classic TIFF and BigTIFF in both byte orders, the directories among the images or together at the front, each slice;
    // then with the link of the fourth directory leading back to the second, or outside the file: the slices before
    // it are read, those after it are errors.
    {
        const uint32_t n = 24, pages = 40;
        std::vector<uint16_t> v((size_t)n*n*pages);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)(i*7 + i/(n*n)*911);
        const std::string path = dir + "/late.tif";
        for(const char* mode : {"w", "w8", "wb", "w8b", "together"}){
            bool ok = true;
            if(!std::strcmp(mode, "together")) ok = writeTiffParallelHelper(path.c_str(), v.data(), 16, "w", n, n, pages, 0, false, "none", 1, 0, 1) == 0;
            else{
                TIFF* t = TIFFOpen(path.c_str(), mode);
                for(uint32_t k = 0; t && k < pages; k++){
                    TIFFSetField(t, TIFFTAG_IMAGEWIDTH, n); TIFFSetField(t, TIFFTAG_IMAGELENGTH, n); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16); TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1);
                    TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 8);
                    for(uint32_t q = 0; q < n/8; q++){ std::vector<uint16_t> strip(&v[(size_t)n*n*k + q*8*n], &v[(size_t)n*n*k + q*8*n] + 8*n); ok = ok && TIFFWriteEncodedStrip(t, q, strip.data(), n*16) >= 0; }
                    ok = ok && TIFFWriteDirectory(t);
                }
                ok = ok && t;
                if(t) TIFFClose(t);
            }
            // (where the directories start and their links stand)
            std::vector<uint8_t> file = readFileBytes(path);
            const bool big = ok && (file[2] == 43 || file[3] == 43), swapped = ok && file[0] == 'M';
            const int linkBytes = big ? 8 : 4;
            auto number = [&](uint64_t at, int bytes){ uint64_t r = 0; for(int i = 0; i < bytes; i++) r |= (uint64_t)file.at(at + (swapped ? bytes - 1 - i : i)) << 8*i; return r; };
            std::vector<uint64_t> starts, links;
            for(uint64_t at = ok ? number(big ? 8 : 4, linkBytes) : 0; at && starts.size() < pages; at = number(links.back(), linkBytes)){
                starts.push_back(at);
                links.push_back(at + (big ? 8 + 20*number(at, 8) : 2 + 12*number(at, 2)));
            }
            ok = ok && starts.size() == pages;
            for(int damage = 0; damage < 3; damage++){
                total++;
                std::string wrong;
                if(ok && damage){
                    const uint64_t to = damage == 1 ? starts[1] : file.size() + 1000;
                    std::vector<uint8_t> hurt = file;
                    for(int i = 0; i < linkBytes; i++) hurt[links[3] + (swapped ? linkBytes - 1 - i : i)] = (uint8_t)(to >> 8*i);
                    FILE* f = std::fopen(path.c_str(), "wb");
                    ok = f && std::fwrite(hurt.data(), 1, hurt.size(), f) == hurt.size();
                    if(f) std::fclose(f);
                }
                for(uint32_t k = 0; ok && k < pages; k++){
                    std::vector<uint16_t> out(n*n, 1);
                    const uint8_t err = readTiffParallel2D(n, n, 1, path.c_str(), out.data(), 16, k, 8, 0);
                    if(damage && k > 3 ? !err : err || std::memcmp(out.data(), &v[(size_t)n*n*k], (size_t)n*n*2)) wrong += " " + std::to_string(k);
                }
                // (slices far past the end: refused at once, also where the links go round)
                for(const uint64_t k : {(uint64_t)1000000, (uint64_t)100000000, (uint64_t)1000000000, ((uint64_t)1 << 32) + 2, UINT64_MAX}){
                    if(!ok || !wrong.empty()) break;
                    std::vector<uint16_t> out(n*n, 1);
                    const auto t0 = std::chrono::steady_clock::now();
                    const uint8_t err = readTiffParallel2D(n, n, 1, path.c_str(), out.data(), 16, k, 8, 0);
                    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if(!err || s > 1) wrong += " " + std::to_string(k) + " (" + std::to_string(s) + " s)";
                }
                // (libtiff's numbers of directories have 32 bits: in every reader, a slice from 2^32 on is an error, not the one of its lower 32)
                for(const uint64_t k : {(uint64_t)1 << 32, ((uint64_t)1 << 32) + 1}) for(int f = 0; ok && f < 4; f++) for(uint8_t flip = 0; flip < 2; flip++){
                    std::vector<uint16_t> out(n*n, 1);
                    const uint8_t err = f == 0 ? readTiffParallel2D(n, n, 1, path.c_str(), out.data(), 16, k, 8, flip) : f == 1 ? readTiffParallel(n, n, 1, path.c_str(), out.data(), 16, k, 8, flip) :
                                        f == 2 ? readTiffParallel2DBak(n, n, 1, path.c_str(), out.data(), 16, k, flip) : readTiffParallelBak(n, n, 1, path.c_str(), out.data(), 16, k, flip);
                    if(!err) wrong += " 2^32 + " + std::to_string(k - ((uint64_t)1 << 32)) + " (reader " + std::to_string(f) + ")";
                }
                if(!ok || !wrong.empty()) failures++;
                std::printf("%s  late slice     %s, %s%s%s\n", ok && wrong.empty() ? "PASS" : "FAIL", mode, damage == 0 ? "whole" : damage == 1 ? "a link back" : "a link outside the file", ok ? "" : ": files not written", wrong.empty() ? "" : (", slices wrong:" + wrong).c_str());
            }
        }
        // (links that go round late: the last of 1,500 directories leads back to the 1,001st)
        for(const char* mode : {"w", "w8"}){
            const uint32_t count = 1500, m = 16;
            bool ok = true;
            std::string wrong;
            total++;
            TIFF* t = TIFFOpen(path.c_str(), mode);
            for(uint32_t k = 0; t && ok && k < count; k++){
                std::vector<uint16_t> image(m*m, (uint16_t)(k + 2));
                TIFFSetField(t, TIFFTAG_IMAGEWIDTH, m); TIFFSetField(t, TIFFTAG_IMAGELENGTH, m); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16); TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1);
                TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, m);
                ok = TIFFWriteEncodedStrip(t, 0, image.data(), m*m*2) >= 0 && TIFFWriteDirectory(t);
            }
            ok = ok && t;
            if(t) TIFFClose(t);
            std::vector<uint8_t> file = readFileBytes(path);
            const bool big = ok && file[2] == 43;
            const int linkBytes = big ? 8 : 4;
            auto number = [&](uint64_t at, int bytes){ uint64_t r = 0; for(int i = 0; i < bytes; i++) r |= (uint64_t)file.at(at + i) << 8*i; return r; };
            std::vector<uint64_t> starts;
            uint64_t link = 0;
            for(uint64_t at = ok ? number(big ? 8 : 4, linkBytes) : 0; at && starts.size() < count; at = number(link, linkBytes)){
                starts.push_back(at);
                link = at + (big ? 8 + 20*number(at, 8) : 2 + 12*number(at, 2));
            }
            ok = ok && starts.size() == count;
            if(ok){
                for(int i = 0; i < linkBytes; i++) file[link + i] = (uint8_t)(starts[1000] >> 8*i);
                FILE* f = std::fopen(path.c_str(), "wb");
                ok = f && std::fwrite(file.data(), 1, file.size(), f) == file.size();
                if(f) std::fclose(f);
            }
            for(const uint64_t k : {(uint64_t)999, (uint64_t)1000, (uint64_t)1499, (uint64_t)1500, (uint64_t)2600, (uint64_t)1000000, (uint64_t)1000000000}){
                if(!ok) break;
                std::vector<uint16_t> out(m*m, 1);
                const auto t0 = std::chrono::steady_clock::now();
                const uint8_t err = readTiffParallel2D(m, m, 1, path.c_str(), out.data(), 16, k, m, 0);
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if((k < count ? err || out != std::vector<uint16_t>(m*m, (uint16_t)(k + 2)) : !err) || s > 1) wrong += " " + std::to_string(k) + " (" + std::to_string(s) + " s)";
            }
            if(!ok || !wrong.empty()) failures++;
            std::printf("%s  late slice     %s, a link back after 1,500 directories%s%s\n", ok && wrong.empty() ? "PASS" : "FAIL", mode, ok ? "" : ": files not written", wrong.empty() ? "" : (", slices wrong:" + wrong).c_str());
        }
        std::remove(path.c_str());
    }

    // ---- A file replaced by another while it is read (Linux: with this program's own open(), see swapName) ----
    // Each read opens the file by its name several times: for its size, for its layout, once a thread, and again in the
    // fallbacks. For each pair of files every pattern of which open finds which is read, so that no luck is needed: the
    // first opens find D, the first file with two strips damaged, whose read goes to the fallbacks, and the rest the first or the second.
    // The size read, the read ends in an error or in the pixels of one of the two files that has this size (in slices of
    // either, where the two are of one size and layout), and writes nothing past the output. Pairs that reach the fallbacks
    // are read also with their directories at the same offsets in both files: elsewhere, the offsets noted with the size
    // lead to no directory of the other file, which ends the fallbacks' reads before they compare anything.
#ifdef __linux__
    {
        struct Kind { const char* name; MixedDir d; uint32_t z; };
        auto lzw = [](uint32_t w, uint32_t h, uint32_t bits, uint32_t spp, uint32_t rps, uint32_t tile, bool planar){
            return MixedDir{w, h, bits, spp, rps, tile, COMPRESSION_LZW, planar}; };
        auto raw = [](MixedDir d){ d.comp = COMPRESSION_NONE; return d; };
        auto tagged = [](MixedDir d, const uint16_t format){ d.format = format; return d; };
        const MixedDir grey = lzw(70, 48, 16, 1, 8, 0, false);
        auto typeOf = [](const MixedDir &d){ return d.format ? d.format : (uint16_t)SAMPLEFORMAT_UINT; };
        struct Pair { const char* what; Kind a, b; int64_t slice; };   // (slice: the one read, -1: all)
        std::vector<Pair> pairs;
        for(const uint32_t pages : {1u, 5u}){
            const char* n = pages == 1 ? "image" : "stack";
            for(const bool stored : {false, true}){
                auto c = [&](const MixedDir &d){ return stored ? raw(d) : d; };
                const Kind a{n, c(grey), pages};
                pairs.push_back({"wider", a, {n, c(lzw(300, 48, 16, 1, 8, 0, false)), pages}, -1});
                pairs.push_back({"longer", a, {n, c(lzw(70, 90, 16, 1, 8, 0, false)), pages}, -1});
                pairs.push_back({"as many pixels, turned", a, {n, c(lzw(48, 70, 16, 1, 8, 0, false)), pages}, -1});
                pairs.push_back({"more bits", a, {n, c(lzw(70, 48, 32, 1, 8, 0, false)), pages}, -1});
                const MixedDir d32 = c(lzw(70, 48, 32, 1, 8, 0, false));   // (without the SampleFormat tag: unsigned)
                pairs.push_back({"floats for untagged", {n, d32, pages}, {n, tagged(d32, SAMPLEFORMAT_IEEEFP), pages}, -1});
                pairs.push_back({"floats for unsigned", {n, tagged(d32, SAMPLEFORMAT_UINT), pages}, {n, tagged(d32, SAMPLEFORMAT_IEEEFP), pages}, -1});
                pairs.push_back({"signed for untagged", {n, d32, pages}, {n, tagged(d32, SAMPLEFORMAT_INT), pages}, -1});
                pairs.push_back({"unsigned, untagged", {n, d32, pages}, {n, tagged(d32, SAMPLEFORMAT_UINT), pages}, -1});
                pairs.push_back({"RGB", a, {n, c(lzw(70, 48, 16, 3, 8, 0, false)), pages}, -1});
                pairs.push_back({"planar RGB", a, {n, c(lzw(70, 48, 16, 3, 8, 0, true)), pages}, -1});
                pairs.push_back({"RGB, chunky and planar", {n, c(lzw(70, 48, 16, 3, 8, 0, false)), pages}, {n, c(lzw(70, 48, 16, 3, 8, 0, true)), pages}, -1});
                pairs.push_back({"other strips", a, {n, c(lzw(70, 48, 16, 1, 5, 0, false)), pages}, -1});
                pairs.push_back({"wider, tiled", {n, c(lzw(70, 48, 16, 1, 0, 16, false)), pages}, {n, c(lzw(300, 48, 16, 1, 0, 32, false)), pages}, -1});
                pairs.push_back({"tiled RGB", a, {n, c(lzw(70, 48, 16, 3, 0, 16, false)), pages}, -1});
            }
        }
        pairs.push_back({"fewer directories", {"stack", grey, 5}, {"stack", grey, 2}, -1});
        pairs.push_back({"fewer directories", {"slice 3", grey, 5}, {"stack", grey, 2}, 3});
        pairs.push_back({"a wider file's slice", {"slice 3", grey, 5}, {"stack", lzw(300, 48, 16, 1, 8, 0, false), 5}, 3});
        const std::string named = dir + "/swapped.tif", file[3] = {dir + "/swap_a.tif", dir + "/swap_b.tif", dir + "/swap_d.tif"};
        const int prevThreads = omp_get_max_threads();
        omp_set_num_threads(3);
        unsigned turn = 0;
        for(const Pair &pair : pairs) for(const bool back : {false, true}) for(const bool together : {false, true}){
            const Kind k[2] = {back ? pair.b : pair.a, back ? pair.a : pair.b};
            const bool damaged = k[0].d.comp == COMPRESSION_LZW && !k[0].d.tile;
            if(together && !damaged) continue;
            total++;
            // the two files, and D: strips 1 and 4 (of slice 0) damaged where the codec notices
            std::vector<uint8_t> want[2];   // (row-major, all slices)
            bool ok = true;
            for(int i = 0; i < 2; i++){
                const MixedDir &d = k[i].d;
                const uint64_t bytes = (uint64_t)d.x*d.y*d.spp*(d.bits/8);
                std::vector<std::vector<uint8_t>> data(k[i].z, std::vector<uint8_t>(bytes));
                for(uint32_t p = 0; p < k[i].z; p++) for(uint64_t j = 0; j < bytes; j++) data[p][j] = (uint8_t)((j*7 + j/251 + 31*p + 101*i + 1) % 253);
                ok = ok && writeMixedTiff(file[i], std::vector<MixedDir>(k[i].z, d), data);
                if(together) ok = ok && moveDirectories(file[i]);
                for(const auto &page : data) want[i].insert(want[i].end(), page.begin(), page.end());
            }
            if(damaged){
                const std::vector<uint8_t> whole = readFileBytes(file[0]);
                FILE* f = std::fopen(file[2].c_str(), "wb");
                ok = f && std::fwrite(whole.data(), 1, whole.size(), f) == whole.size() && ok;
                if(f) std::fclose(f);
                for(const uint64_t strip : {1, 4}){
                    uint64_t at = 0, count = 0;
                    ok = ok && stripLocation(file[2], pair.slice > 0 && (uint64_t)pair.slice < k[0].z ? (uint64_t)pair.slice : 0, strip, &at, &count);
                    f = std::fopen(file[2].c_str(), "r+b");
                    const std::vector<uint8_t> junk(count, 0xFF);
                    ok = f && !std::fseek(f, (long)at, SEEK_SET) && std::fwrite(junk.data(), 1, junk.size(), f) == junk.size() && ok;
                    if(f) std::fclose(f);
                }
            }
            const bool alike = k[0].d.x == k[1].d.x && k[0].d.y == k[1].d.y && k[0].d.bits == k[1].d.bits && k[0].d.spp == k[1].d.spp && typeOf(k[0].d) == typeOf(k[1].d);
            // (files that differ in the tag alone: no read of the two may fail, where the offsets noted with the size suit both)
            const bool sound = alike && k[0].d.format != k[1].d.format && (together || k[0].z == 1);
            // one read with the files the pattern names: 0 an error, 1 or 2 the first's or the second's pixels, 3 slices of either, -1 wrong
            auto readOne = [&](const std::vector<std::string> &pattern, const bool flip){
                swapPattern = pattern;
                swapOpens = 0;
                swapName = named.c_str();
                TiffInfo info;
                int got = 0;
                std::vector<uint64_t> range;
                if(pair.slice >= 0) range = {(uint64_t)pair.slice, (uint64_t)pair.slice + 1};
                if(getTiffInfo(named.c_str(), info) == 0 && (range.empty() || range[1] <= info.z)){
                    const uint64_t slices = range.empty() ? info.z : 1, pixels = info.x*info.y, es = info.bits/8, sliceBytes = pixels*info.samples*es, bytes = slices*sliceBytes;
                    // (a guard after the output, which an overflow by the samples of RGB fits into; under AddressSanitizer it sees to that)
#ifdef __SANITIZE_ADDRESS__
                    const uint64_t guard = 0;
#else
                    const uint64_t guard = 4*bytes + 4096;
#endif
                    uint8_t* const out = (uint8_t*)std::malloc(bytes + guard);
                    std::memset(out, 0xA5, bytes + guard);
                    const bool read = readTiffParallelInfo(named.c_str(), info, (void*)out, flip, range) != nullptr;
                    bool clean = true;
                    for(uint64_t j = bytes; j < bytes + guard; j++) clean = clean && out[j] == 0xA5;
                    if(!clean) got = -1;
                    else if(read){
                        std::vector<uint8_t> rows(out, out + bytes);
                        if(flip) for(uint64_t z1 = 0; z1 < slices; z1++) for(uint64_t c = 0; c < info.samples; c++) for(uint64_t x1 = 0; x1 < info.x; x1++) for(uint64_t y1 = 0; y1 < info.y; y1++)
                            std::memcpy(&rows[z1*sliceBytes + ((y1*info.x + x1)*info.samples + c)*es], out + z1*sliceBytes + ((c*info.x + x1)*info.y + y1)*es, es);
                        // (each strip's rows of one file or the other; all of one where their sizes differ)
                        int from = 0;
                        for(uint64_t at = 0, step = sliceBytes/info.y; at < bytes && from >= 0; at += step){
                            int of = 0;
                            for(int i = 0; i < 2; i++){
                                const uint64_t skip = pair.slice >= 0 ? (uint64_t)pair.slice*sliceBytes : 0;
                                if(k[i].d.x == info.x && k[i].d.y == info.y && k[i].d.bits == info.bits && k[i].d.spp == info.samples && typeOf(k[i].d) == info.sampleFormat &&
                                   skip + at + step <= want[i].size() && !std::memcmp(&rows[at], &want[i][skip + at], step)) of |= 1 << i;
                            }
                            from = of == 0 || (!alike && from && !(from & of)) ? -1 : from | of;
                        }
                        got = from;
                    }
                    std::free(out);
                }
                swapName = nullptr;
                return got;
            };
            // (what the library prints is not of interest)
            std::fflush(stdout);
            const int saved = dup(1), saved2 = dup(2), null = ::open("/dev/null", O_WRONLY);
            dup2(null, 1);
            dup2(null, 2);
            const int plainFirst = ok ? readOne({file[0]}, false) : -1;
            const int own = swapOpens;
            int opens = own;
            if(ok) readOne({file[1]}, false);
            opens = std::max<int>(opens, swapOpens);
            int most = opens, reads = 0, errors = 0, wholes = 0, wrong = 0, refused = 0;   // (refused: errors without the damaged file)
            bool fell = !damaged;
            if(damaged){
                // (more opens than the same file undamaged: the fallback's. Not more than the other file's, which may have more slices and so
                // more readers: a worker of the fallback that finds another one's error does not open the file any more. So the most of a few reads)
                most = 0;
                fell = true;
                for(int i = 0; i < 5; i++){
                    readOne({file[2]}, false);
                    fell = fell && (swapOpens > own || (pair.slice >= 0 && (uint64_t)pair.slice >= k[0].z));
                    most = std::max<int>(most, swapOpens);
                }
            }
            std::string first;
            for(int m = 0; ok && m < (damaged ? most : 1); m++)
                for(uint32_t bits = 0; bits < (1u << ((m ? most : opens) - m)); bits++){
                    std::vector<std::string> pattern(m, file[2]);
                    for(int i = 0; i < (m ? most : opens) - m; i++) pattern.push_back(file[bits >> i & 1]);
                    const int got = readOne(pattern, turn++ % 3 == 0);
                    reads++;
                    if(got < 0){
                        if(!wrong++) for(const std::string &q : pattern) first += q == file[0] ? 'A' : q == file[1] ? 'B' : 'D';
                    }
                    else (got ? wholes : errors)++;
                    refused += !got && !m;
                }
            std::fflush(stdout);
            dup2(saved, 1);
            dup2(saved2, 2);
            close(saved);
            close(saved2);
            close(null);
            const bool pass = ok && plainFirst == (pair.slice >= 0 && back && k[0].z <= (uint64_t)pair.slice ? 0 : 1) && fell && !wrong && (errors || alike) && wholes && !(sound && refused);
            std::printf("%s  %-14s %s, %s (%s%s%s): %d reads of up to %d opens, %d whole, %d errors, %d WRONG%s%s%s\n", pass ? "PASS" : "FAIL", "replaced", k[0].name, pair.what,
                        k[0].d.comp == COMPRESSION_LZW ? "lzw" : "none", back ? ", the other way round" : "", together ? ", directories together" : "", reads, most, wholes, errors, wrong, wrong ? ", first with the files " : "", first.c_str(),
                        !ok ? "; files not written" : !fell ? "; the damaged file did not reach the fallback" : sound && refused ? "; a sound read refused" : "");
            if(!pass) failures++;
            for(const std::string &q : file) std::remove(q.c_str());
        }
        omp_set_num_threads(prevThreads);
    }
#endif

    // ---- A file cut short, filled and cut short again while getTiffInfo and getImageSizeZ count its directories, or its space
    // made, its bytes written and the file cut short again (Linux: with this program's own read(), see cutReads): at whatever
    // read, the count is right or the answer is an error, never a shorter stack ----
#ifdef __linux__
    for(const char* mode : {"w", "wc", "long directories"}){
        total++;
        const std::string path = dir + "/cutagain.tif";
        const std::vector<uint16_t> v(16*16*4, 7);
        TiffInfo whole, info;
        cutFrom = cutTo = cutAgain = 1L << 40;   // (never)
        bool ok = true;
        if(mode[0] == 'l'){   // (longer than what is read at once of the last one)
            const std::vector<uint8_t> b = stackByHand(false, false, 60);
            std::ofstream(path, std::ios::binary).write((const char*)b.data(), (std::streamsize)b.size());
        }
        else ok = !writeTiffParallelHelper(path.c_str(), v.data(), 16, mode, 16, 16, 4, 0, false, "lzw", 1, 0, 1);
        readsMet = 0;
        cutReads = true;
        ok = ok && !getTiffInfo(path.c_str(), whole) && whole.z == 4 && whole.offsets.size() == 4 && readsMet;
        const long reads = readsMet;
        long calls = 0, shorter = 0;
        std::string first;
        std::fflush(stdout);
        const int saved = dup(1), savedErr = dup(2), null = open("/dev/null", O_WRONLY);   // (getImageSizeZ prints why it fails, and libtiff each time)
        dup2(null, 1);
        dup2(null, 2);
        close(null);
        // (the second time from the byte behind on: as a whole, or from the last directory on. Zeros again only soon after the
        // first cut: later they can come just where the last link is asked for, and pass for its 0)
        const struct { bool zeros, zerosAgain; off_t behind; long soon; } ways[] = {{false, false, 0, 48}, {false, false, (off_t)(ok ? whole.offsets[3] : 0), 48},
            {true, false, 0, 48}, {true, false, (off_t)(ok ? whole.offsets[3] : 0), 48}, {false, true, 0, 4}};
        // (and the same while the file is looked at a second time, its last directory having been cut off at the first look)
        for(const bool second : {false, true}){
        cutSecond = second && ok ? (off_t)whole.offsets[3] : 0;
        const long most = mode[0] == 'l' ? 12 : 48;   // (a count of long directories takes ten times as long)
        for(const auto &way : ways) for(long a = 0; ok && a < reads; a++) for(long b = a; b < a + std::min(most, 24L); b++) for(long c = b; c < b + std::min(most, way.soon); c++){
            cutBehind = way.behind; zerosFirst = way.zeros; zerosAgain = way.zerosAgain;
            cutFrom = a; cutTo = b; cutAgain = c; readsMet = 0; opensMet = 0;
            calls++;
            bool wrong = getTiffInfo(path.c_str(), info) == 0 && info.z != 4;
            readsMet = 0; opensMet = 0;
            const uint32_t z = wrong ? (uint32_t)info.z : getImageSizeZ(path.c_str());
            wrong = wrong || (z && z != 4);
            if(wrong && !shorter++)
                first = " (first: " + std::string(way.zeros ? "zeros in" : "cut in") + " reads " + std::to_string(a) + " to " + std::to_string(b) + ", " + (way.zerosAgain ? "zeros" : "cut") + " from " + std::to_string(c) + ": " + std::to_string(z) + " slices" + (second ? ", second look" : "") + ")";
        }
        }
        cutReads = false;
        cutSecond = 0;
        std::fflush(stdout);
        dup2(saved, 1);
        dup2(savedErr, 2);
        close(saved);
        close(savedErr);
        if(!ok || shorter) failures++;
        std::printf("%s  cut while counted  %s: %ld reads a call, %ld calls, %ld a shorter stack without an error%s%s\n", ok && !shorter ? "PASS" : "FAIL",
                    mode, reads, calls, shorter, first.c_str(), ok ? "" : "; the file was not read whole, or by no read()");
        std::remove(path.c_str());
    }
#endif

    // ---- The last directory's link, by which a list of directories ends, as the last bytes of the file: read with its directory
    // where that is short, by itself where it is long, in either byte order. The file is whole with it, and cut short without its last byte ----
    for(const bool big : {false, true}) for(const bool swapped : {false, true}){
        total++;
        const std::string path = dir + "/lastlink.tif";
        std::string wrong;
        for(const uint32_t more : {0u, 14u, 15u, 16u, 31u, 32u, 33u, 300u}){
            const int field = big ? 8 : 4, tags = 9 + (int)more;
            std::vector<uint8_t> b = stackByHand(big, swapped, more);
            TiffInfo info;
            int got[3];
            for(int cut = 0; cut < 3; cut++){   // (whole, without the last byte, and with a last link that leads out of the file)
                if(cut == 2) for(int i = 0; i < field; i++) b[b.size() - field + i] = i == (swapped ? field - 3 : 2) ? 1 : 0;   // (65536)
                std::ofstream(path, std::ios::binary).write((const char*)b.data(), (std::streamsize)(b.size() - (cut == 1)));
                got[cut] = getTiffInfo(path.c_str(), info);
                if(got[cut] != (cut ? 2 : 0) || info.z != 4)
                    wrong += (wrong.empty() ? "" : ", ") + std::to_string(tags) + " tags, " + (cut == 1 ? "without the last byte" : cut ? "leading out of the file" : "whole") + ": " + std::to_string(got[cut]) + " and " + std::to_string(info.z) + " slices";
            }
        }
        if(!wrong.empty()) failures++;
        std::printf("%s  last link           %s, %s: %s\n", wrong.empty() ? "PASS" : "FAIL", big ? "BigTIFF" : "classic", swapped ? "big-endian" : "little-endian", wrong.empty() ? "as it is" : wrong.c_str());
        std::remove(path.c_str());
    }

    std::printf("\n%d/%d round trips passed\n", total - failures, total);
    return failures ? 1 : 0;
}
