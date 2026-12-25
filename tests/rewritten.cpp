// A TIFF written again in place, cut to 0 bytes and filled anew, while other threads open and read it (Linux): the process
// lives, and each call gives what the old file or the new one holds, or an error. An image can hold parts of both, and zeros:
// a read(2) that meets the cut can return all the bytes asked for with zeros among them, as pread alone was seen to do on
// tmpfs (436 of 81 million, whole slices). Such images are few, and none holds anything that no read put there. A file that is
// mapped into memory ends the process there: what is touched behind the file's new end is a bus error (SIGBUS), which no error
// can be made of.
// A process of its own writes the file without pause, two images in turn. Each kind of call runs in another one, by two threads,
// for a second and a half (longer, 20 s at most, until it has met both a whole file and one cut short), so that one that is
// ended by a signal is a failure of its own. Until a call has met a whole file, the writer leaves each one whole until a call that began
// after it was has ended (not for a time, which on a busy machine may never be enough for a call that opens the file twice). A description of 1 MiB, read with the first directory, makes a cut meet the reading of it.
// The last kinds read a file written again as one of other images: of another width, height, sample size, strips, tiles or number of
// samples a pixel. Their pixels can then be anything, but nothing may be written past the output, or past a reader's own buffers
// (which only a build with AddressSanitizer is sure to tell). The one before them reads an image written again with strips of other
// heights: no pixel of the output may be left unread without an error.
// usage: rewrittenTest <folder>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <new>
#include <string>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "tiffio.h"

static const uint32_t N = 32, Z = 3, Page = 4096, Text = 1 << 20;
static const uint16_t A = 0x1111, B = 0x2222;

// Z directories of N x N, 16 bits, a strip each in a page of its own, and the text of the first
// (rows: a strip's, of N or fewer; the places and lengths of several strips are in the first page)
static std::string file(const uint16_t value, const bool imageJ, const uint32_t rows = N){
    std::string f(Page, '\0');
    auto put = [&](const size_t at, const uint32_t v, const int bytes){ std::memcpy(&f[at], &v, (size_t)bytes); };
    std::memcpy(&f[0], "II*\0", 4);
    for(uint32_t z = 0; z < Z; z++){
        const uint32_t dir = 64 + 256*z;
        put(z ? dir - 256 + 2 + 12*9 : 4, dir, 4);
        const uint32_t tags[9][3] = {{256, 4, N}, {257, 4, N}, {258, 3, 16}, {259, 3, 1}, {262, 3, 1}, {270, 2, Page*(1 + Z)}, {273, 4, Page*(1 + z)}, {278, 4, rows}, {279, 4, N*rows*2}};
        const uint32_t strips = N/rows, lists = 1024 + 512*z;
        put(dir, 9, 2);
        for(uint32_t t = 0; t < 9; t++){
            put(dir + 2 + 12*t, tags[t][0], 2);
            put(dir + 4 + 12*t, tags[t][1], 2);
            const bool text = tags[t][0] == 270;
            put(dir + 6 + 12*t, !text ? 1 : z ? 2 : Text, 4);
            put(dir + 10 + 12*t, text && z ? 'x' : tags[t][2], 4);
            if(strips > 1 && (tags[t][0] == 273 || tags[t][0] == 279)){
                const bool places = tags[t][0] == 273;
                put(dir + 6 + 12*t, strips, 4);
                put(dir + 10 + 12*t, lists + (places ? 0 : 256), 4);
                for(uint32_t s = 0; s < strips; s++) put(lists + (places ? 0 : 256) + 4*s, places ? tags[t][2] + s*N*rows*2 : tags[t][2], 4);
            }
        }
    }
    for(uint32_t z = 0; z < Z; z++){ f.resize(Page*(2 + z)); for(uint32_t i = 0; i < N*N; i++) std::memcpy(&f[Page*(1 + z) + 2*i], &value, 2); }
    std::string text = imageJ ? "ImageJ=1.53\nimages=3\n" : "an image\n";
    text.resize(Text - 1, '.');
    return f + text + '\0';
}

// The files that take each other's place: plain ones and ImageJ's of the two images; the two in strips of 8 rows and of 4; or an image of W x W with 16 bits first, and
// others in turn with it (Sizes: all of one sample a pixel)
enum Kind { Plain, ImageJ, Strips, Sizes, Samples };
static const uint32_t W = 64;
static std::vector<std::string> files(const Kind kind, const std::string &scratch){
    if(kind == Plain || kind == ImageJ) return {file(B, kind == ImageJ), file(A, kind == ImageJ)};
    if(kind == Strips) return {file(B, false, 8), file(A, false, 4)};
    std::vector<std::string> all;
    auto add = [&](const uint32_t w, const uint32_t h, const int spp, const int bits, const uint32_t rows, const uint32_t tile, const uint16_t compression, const bool planar){
        TIFF* t = TIFFOpen(scratch.c_str(), "w");
        const std::vector<uint8_t> v(1 << 20, 0x11);
        for(uint32_t z = 0; t && z < Z; z++){
            TIFFSetField(t, TIFFTAG_IMAGEWIDTH, w); TIFFSetField(t, TIFFTAG_IMAGELENGTH, h); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, bits); TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, spp);
            TIFFSetField(t, TIFFTAG_COMPRESSION, compression); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, spp == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
            TIFFSetField(t, TIFFTAG_PLANARCONFIG, planar ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
            if(tile){ TIFFSetField(t, TIFFTAG_TILEWIDTH, tile); TIFFSetField(t, TIFFTAG_TILELENGTH, tile); }
            else TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, rows);
            for(uint32_t i = 0; tile && i < TIFFNumberOfTiles(t); i++) TIFFWriteEncodedTile(t, i, (void*)v.data(), TIFFTileSize(t));
            for(uint32_t i = 0; !tile && i < TIFFNumberOfStrips(t); i++) TIFFWriteEncodedStrip(t, i, (void*)v.data(), TIFFStripSize(t));
            TIFFWriteDirectory(t);
        }
        if(t) TIFFClose(t);
        std::string f;
        std::vector<char> b(1 << 16);
        if(FILE* i = std::fopen(scratch.c_str(), "rb")){ for(size_t n; (n = std::fread(b.data(), 1, b.size(), i)) > 0;) f.append(b.data(), n); std::fclose(i); }
        unlink(scratch.c_str());
        all.push_back(f);
    };
    add(W, W, 1, 16, 8, 0, COMPRESSION_NONE, false);
    add(8*W, W, 1, 16, W, 0, COMPRESSION_NONE, false);
    add(W, 8*W, 1, 16, 8*W, 0, COMPRESSION_LZW, false);
    add(8*W, 8*W, 1, 16, 0, 4*W, COMPRESSION_NONE, false);
    add(W, W, 1, 64, 8, 0, COMPRESSION_LZW, false);
    add(W, W, 1, 16, W, 0, COMPRESSION_ADOBE_DEFLATE, false);
    if(kind == Samples){ add(W, W, 3, 16, 8, 0, COMPRESSION_NONE, false); add(W, W, 3, 16, 8, 0, COMPRESSION_LZW, true); }
    return all;
}

// What the process that reads tells the one that writes: whether a call has met a whole file, and how many have ended
struct Told { std::atomic<int> whole{0}, ended{0}; };
static Told* told = nullptr;

// Writes it again until the process is ended. (One file held open: some file systems write a file out as it is closed after a cut to 0)
[[noreturn]] static void writeAgain(const std::string &path, const std::vector<std::string> &with){
#ifdef __linux__
    prctl(PR_SET_PDEATHSIG, SIGKILL);
#else
    alarm(150);
#endif
    const int fd = open(path.c_str(), O_WRONLY);
    for(size_t k = 0; fd >= 0; k++){
        // (the first one every other time)
        const std::string &f = with[k % 2 ? 0 : 1 + k/2 % (with.size() - 1)];
        if(ftruncate(fd, 0)) break;
        for(size_t at = 0; at < f.size();){
            const ssize_t n = pwrite(fd, f.data() + at, std::min<size_t>(f.size() - at, 65536), (off_t)at);
            if(n <= 0) _exit(1);
            // (left cut short for a moment, so that a busy machine's readers meet it too, but not every time: without the pause
            // more readers meet the cut between two looks at the file)
            if(!at && k % 4 < 2) usleep(100);
            at += (size_t)n;
        }
        usleep(300);
        // (of three calls that end from here on, by two threads, one began after the file was whole)
        const int ended = told->ended;
        for(int ms = 0; ms < 10000 && !told->whole && told->ended - ended < 3; ms++) usleep(1000);
    }
    _exit(1);
}

enum Got { Whole, Error, Wrong, Mixed };
static const uint16_t Unread = 0x3333;
// The first wrong size that a kind of call gave, which the reading process sends with its counts
static char wrongSize[96] = "";
static std::atomic<bool> wrongSizeSet{false};
static Got sizeIs(const uint64_t x, const uint64_t y, const uint64_t z, const uint64_t bits){
    if(x == N && y == N && z == Z && bits == 16) return Whole;
    if(!wrongSizeSet.exchange(true))
        std::snprintf(wrongSize, sizeof wrongSize, "%llu x %llu x %llu, %llu bits", (unsigned long long)x, (unsigned long long)y, (unsigned long long)z, (unsigned long long)bits);
    return Wrong;
}
struct Call { const char* name; Kind kind; std::function<Got(const char*)> f; };
// (each slice wholly one of the two images; Mixed: of samples of both, or zeros)
static Got slices(const std::vector<uint16_t> &v){
    Got got = Whole;
    for(size_t z = 0; z*N*N < v.size(); z++) for(size_t i = z*N*N; i < (z + 1)*N*N; i++){
        if(v[i] != A && v[i] != B && v[i] != 0) return Wrong;
        if(v[i] != v[z*N*N] || v[i] == 0) got = Mixed;
    }
    return got;
}
// An output of so many bytes, with bytes behind it that no read may write
struct Out {
    static const size_t Behind = 1 << 16;
    std::unique_ptr<uint8_t[]> v;
    size_t n;
    explicit Out(const size_t bytes) : v(new uint8_t[bytes + Behind]), n(bytes) { std::memset(v.get() + n, 0x5A, Behind); }
    void* at(){ return v.get(); }
    Got after(const bool read){ return std::count(v.get() + n, v.get() + n + Behind, 0x5A) != (std::ptrdiff_t)Behind ? Wrong : read ? Whole : Error; }
};
static const std::vector<Call> calls{
    {"getTiffInfo", Plain, [](const char* p){ TiffInfo i; if(getTiffInfo(p, i)) return Error; return sizeIs(i.x, i.y, i.z, i.bits); }},
    {"getImageSize", Plain, [](const char* p){ uint64_t* d = getImageSize(p); if(!d) return Error; const Got r = sizeIs(d[1], d[0], d[2], 16); std::free(d); return r; }},
    {"getDataType", Plain, [](const char* p){ const uint64_t b = getDataType(p); return b == 16 ? Whole : b ? Wrong : Error; }},
    // (these two say 1 for a file they cannot open, too)
    {"getSamplesPerPixel", Plain, [](const char* p){ return getSamplesPerPixel(p) == 1 ? Whole : Wrong; }},
    {"getSampleFormat", Plain, [](const char* p){ return getSampleFormat(p) == 1 ? Whole : Wrong; }},
    // (0, as the file has three directories, and for an error)
    {"isImageJIm", ImageJ, [](const char* p){ isImageJIm(p); return Whole; }},
    {"imageJImGetZ", ImageJ, [](const char* p){ const uint64_t z = imageJImGetZ(p); return z == Z ? Whole : z ? Wrong : Error; }},
    {"readTiffParallel2D of the last slice", Plain, [](const char* p){ std::vector<uint16_t> v(N*N, Unread); return readTiffParallel2D(N, N, 1, p, v.data(), 16, Z - 1, N, 0) ? Error : slices(v); }},
    {"readTiffParallel2D of the first slice, MATLAB's layout", Plain, [](const char* p){ std::vector<uint16_t> v(N*N, Unread); return readTiffParallel2D(N, N, 1, p, v.data(), 16, 0, N, 1) ? Error : slices(v); }},
    {"readTiffParallel", Plain, [](const char* p){ std::vector<uint16_t> v(N*N*Z, Unread); return readTiffParallel(N, N, Z, p, v.data(), 16, 0, N, 0) ? Error : slices(v); }},
    {"readTiffParallelInfo", Plain, [](const char* p){
        TiffInfo i;
        if(getTiffInfo(p, i)) return Error;
        if(sizeIs(i.x, i.y, i.z, i.bits) == Wrong) return Wrong;
        std::vector<uint16_t> v(N*N*Z, Unread);
        return readTiffParallelInfo(p, i, v.data(), 1) ? slices(v) : Error; }},
    // (a value of no file is one that the read left there: what it reads by the wrong places is all A or B, or the first page's, with no such value)
    {"readTiffParallel2D of a slice, in strips of other heights", Strips, [](const char* p){
        std::vector<uint16_t> v(N*N, Unread);
        if(readTiffParallel2D(N, N, 1, p, v.data(), 16, Z - 1, N, 0)) return Error;
        return std::count(v.begin(), v.end(), Unread) ? Wrong : std::count(v.begin(), v.end(), v[0]) == (std::ptrdiff_t)v.size() && v[0] ? Whole : Mixed; }},
    {"readTiffParallel2D, row-major, of other sizes", Sizes, [](const char* p){ Out v(W*W*2); return v.after(!readTiffParallel2D(W, W, 1, p, v.at(), 16, Z - 1, 8, 0)); }},
    {"readTiffParallel2D, MATLAB's layout, of other sizes", Sizes, [](const char* p){ Out v(W*W*2); return v.after(!readTiffParallel2D(W, W, 1, p, v.at(), 16, 0, 8, 1)); }},
    {"readTiffParallel of other sizes", Sizes, [](const char* p){ Out v(W*W*2*Z); return v.after(!readTiffParallel(W, W, Z, p, v.at(), 16, 0, 8, 0)); }},
    {"readTiffParallelInfo of other sizes and samples", Samples, [](const char* p){
        TiffInfo i;
        if(getTiffInfo(p, i) || !i.z) return Error;
        Out v(i.x*i.y*i.z*i.samples*(i.bits/8));
        return v.after(readTiffParallelInfo(p, i, v.at(), 0)); }},
    {"readTiffParallelInfo of a slice, MATLAB's layout, of other sizes and samples", Samples, [](const char* p){
        TiffInfo i;
        if(getTiffInfo(p, i) || !i.z) return Error;
        Out v(i.x*i.y*i.samples*(i.bits/8));
        return v.after(readTiffParallelInfo(p, i, v.at(), 1, {0})); }},
};

static bool tooMany(const int whole, const int mixed){ return whole >= 2000 && mixed > whole/100; }
// One kind of call, by two threads: 0 if all went right, and otherwise what went wrong
static int run(const Call &c, const std::string &path, const size_t least, int (&counts)[4]){
    std::atomic<int> n[4] = {{0}, {0}, {0}, {0}};
    const auto t0 = std::chrono::steady_clock::now();
    auto since = [&]{ return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    // (whether calls met a file cut short, for those that do not say so: by its size)
    std::atomic<bool> cut{false};
    auto reads = [&]{
        setCallThreads(2);
        while(since() < 1.5 || (since() < 20 && !(n[Whole] && (n[Error] || cut)))){
            const Got got = c.f(path.c_str());
            n[got]++;
            if(got == Whole) told->whole = 1;
            told->ended++;
            const int fd = open(path.c_str(), O_RDONLY);
            if(lseek(fd, 0, SEEK_END) < (off_t)least) cut = true;
            close(fd);
        }
    };
    std::thread a(reads), b(reads);
    a.join();
    b.join();
    for(int k = 0; k < 4; k++) counts[k] = n[k];
    // (the mixing itself is the file system's, one in 100,000 or fewer. The limit is for a library that mixes more than it does: one in a
    // hundred, judged where there are whole images enough)
    return n[Wrong] ? 1 : tooMany(n[Whole], n[Mixed]) ? 5 : !n[Whole] ? 2 : !n[Error] && !cut ? 3 : 0;
}

int main(int argc, char** argv){
    if(argc < 2){ std::printf("usage: rewrittenTest <folder>\n"); return 2; }
    int failed = 0;
    void* shared = mmap(nullptr, sizeof(Told), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if(shared == MAP_FAILED){ std::printf("FAIL  no memory for the two processes\n"); return 1; }
    for(const Call &c : calls){
        told = new(shared) Told;
        const std::string path = std::string(argv[1])+"/rewritten_"+std::to_string(getpid())+".tif";
        const std::vector<std::string> with = files(c.kind, path);
        const std::string &first = with[0];
        size_t least = first.size();
        for(const std::string &f : with) least = std::min(least, f.size());
        FILE* o = std::fopen(path.c_str(), "wb");
        if(!o || std::fwrite(first.data(), 1, first.size(), o) != first.size() || std::fclose(o)){ std::printf("FAIL  could not write %s\n", path.c_str()); return 1; }
        std::fflush(stdout);
        const pid_t writer = fork();
        if(writer == 0) writeAgain(path, with);
        int say[2];
        if(writer < 0 || pipe(say)){ std::printf("FAIL  no process or no pipe\n"); return 1; }
        const pid_t reader = fork();
        if(reader == 0){
            alarm(120);
            // (the library's messages of files that cannot be read)
            const int none = open("/dev/null", O_WRONLY);
            dup2(none, 1);
            dup2(none, 2);
            int counts[4] = {0, 0, 0, 0};
            const int e = run(c, path, least, counts);
            const ssize_t w = write(say[1], counts, sizeof counts), t = write(say[1], wrongSize, sizeof wrongSize);
            _exit(w == (ssize_t)sizeof counts && t == (ssize_t)sizeof wrongSize ? e : 4);
        }
        close(say[1]);
        int status = 0, counts[4] = {0, 0, 0, 0};
        const bool ended = reader > 0 && waitpid(reader, &status, 0) == reader;
        char size[sizeof wrongSize] = "";
        const bool said = read(say[0], counts, sizeof counts) == (ssize_t)sizeof counts && read(say[0], size, sizeof size) == (ssize_t)sizeof size;
        close(say[0]);
        int w = 0;
        const bool wrote = waitpid(writer, &w, WNOHANG) == 0;
        kill(writer, SIGKILL);
        if(wrote) waitpid(writer, &w, 0);
        unlink(path.c_str());
        const bool good = ended && said && wrote && WIFEXITED(status) && WEXITSTATUS(status) == 0;
        failed += !good;
        std::printf("%s  %s of a file written again meanwhile: %s%d right, %d errors, %d of both images or zeros, %d wrong%s%s\n", good ? "PASS" : "FAIL", c.name,
                    ended && WIFSIGNALED(status) ? ("ENDED BY "+std::string(strsignal(WTERMSIG(status)))+"; ").c_str() : "", counts[Whole], counts[Error], counts[Mixed], counts[Wrong],
                    size[0] ? (" (first: " + std::string(size) + ", where both files are " + std::to_string(N) + " x " + std::to_string(N) + " x " + std::to_string(Z) + ", 16 bits)").c_str() : "",
                    !wrote ? "; the writer ended" : good || counts[Wrong] || !said ? "" : tooMany(counts[Whole], counts[Mixed]) ? "; too many of both or zeros" : !counts[Whole] ? "; no whole file met" : "; no file cut short met");
    }
    std::printf("%d of %d kinds of call right\n", (int)calls.size() - failed, (int)calls.size());
    return failed ? 1 : 0;
}
