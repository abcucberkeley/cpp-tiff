// Room around the buffer that a GPU read's zstd strips are decoded to (gpuroom.h, roomAround in gpucommon.h), without a GPU: tests/fakecuda.cpp, built as a driver
// that has the virtual memory calls, and tests/fakenvcomp6.cpp. Every read is checked for its values, and what a strip's check was told of the room around it
// against what there is. Usage: gpuRoomReadTest <folder>; needs the environment that CMakeLists.txt gives its test
//   R1 strips followed at first, then buffers with room and none followed; all of it back when the buffers are released; CPPTIFF_GPU_ROOM=0: never
//   R2 only once enough sequences were followed, at the same read each time; with more threads later, but not where one strip a read is followed
//   R3 at every amount of free memory the same parts, route and errors with the room and without, also where memory runs short once the buffers have it
//      and once more with everything released before each read, so that each read that has the memory for it makes the room
//   R4 each of the calls refused in turn
//   R5 such a buffer stays while anything is at work on the context's streams, and goes afterwards
//   R6 the context reset
//   R7 lent memory, in which there is no such room
//   R8 four threads
//   R9 a read whose GPU work does not end in time: its buffer stays until that work has ended
//   R10 the buffers released while another thread reads
//   R11 another program takes all the free memory between two reads: the next goes the way it goes without the room
//   R12 a process's first such buffer takes long to make, and long to check: another thread's reads, which must make buffers, and its release of the buffers go on meanwhile
//   R27 the program's own work before the read goes on for longer than the read's limit, and holds up every stream: the first such buffer is made after it (in a process of its own)
//   R26 work that never ends when the first such buffer is checked: the read goes on with a plain buffer and is given up after its limit once more (in a process of its own)
//   R13 streams that say "not ready" for 1 ms after their event, and for good
//   R15 how often room is made in loops whose reads let it go
//   R16 a strip decoded on over the end mark, in a buffer with room: the read made again on the CPU, its values right and no error; without the room, an error
//   R17 the context reset while two reads hold buffers with room: those stay, whose work was not seen to end
//   R18 a part whose strips are read before its buffers are made
//   R28 room around the buffer of one of a read's two slots: each part's strips are told of their own buffer's
//   R19 work that never ends, in both slots of a read with room: the read gives up in time, later ones are refused at once, nothing is unmapped, given back or used
//       again, not after a reset of the context either, and the process ends by itself
//   R20 a read short of memory beside such work of another thread's: it unmaps nothing
//   R21 strips of a higher level: the room is made for them too, and none is followed then
//   R24 a strip that needs a little more behind it than the room and the buffer have is followed, and one that has it is not
//   R25 a file whose buffers are smaller than the room's block gets the shortest room, and none of its strips are followed then
//   R22 a stack read in two halves, as the free memory asks (mayHalve in gpureadtiff.cpp): the room is made for their buffers, and later reads keep both
//   R23 the room made in the very read whose strips would be followed too long, before any is: with every amount of free memory that read goes the way it goes without the
//       room, nvCOMP's start in it too, and each of the calls refused in turn leaves its strips followed; and by the time reckoned
//   R14 an error that ended the context: nothing is unmapped, whose work may still run
// (not held by any row: that a read holding the turn to make buffers makes no room in the read itself. It would hardly ever get it, being short of memory, but the reads that wait for the turn would wait
// for its try and its making too; and that a read that sends its strips in pieces does not, where the making would wait behind the copies under way)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "tiffio.h"
typedef unsigned long long Ptr;
static int total = 0, failures = 0;
static void check(const bool ok, const std::string &what){ total++; failures += !ok; std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); std::fflush(stdout); }
// (a clock of the program's own, for the check of how long a release asks: it stands but for 0.1 us each time that it is looked at and for what is slept. The library
// and the stand-in take both functions from this program)
static std::atomic<int64_t> clockNs{0};      // (0: the machine's)
static int machineClock(clockid_t id, struct timespec* t){ static const auto f = (int(*)(clockid_t, struct timespec*))dlsym(RTLD_NEXT, "clock_gettime"); return f(id, t); }
extern "C" int clock_gettime(clockid_t id, struct timespec* t) noexcept {
    if(id != CLOCK_MONOTONIC || !clockNs.load()) return machineClock(id, t);
    const int64_t ns = clockNs.fetch_add(100);
    t->tv_sec = (time_t)(ns/1000000000);
    t->tv_nsec = (long)(ns%1000000000);
    return 0;
}
extern "C" int nanosleep(const struct timespec* t, struct timespec* rest){
    static const auto machine = (int(*)(const struct timespec*, struct timespec*))dlsym(RTLD_NEXT, "nanosleep");
    if(!clockNs.load()) return machine(t, rest);
    clockNs += (int64_t)t->tv_sec*1000000000 + t->tv_nsec;
    return 0;
}
// (back to the machine's once that is as far on: no time goes backwards)
static void ownClock(const bool on){
    const auto now = []{ struct timespec t; machineClock(CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec*1000000000 + t.tv_nsec; };
    if(on){ clockNs = now(); return; }
    while(now() < clockNs.load()) std::this_thread::yield();
    clockNs = 0;
}
static const uint64_t MiB = 1 << 20, X = 1024, Y = 512, ease = 6144*MiB;    // (slices of 1 MiB)
struct File { std::string path; std::vector<uint16_t> v; };
static File make(const std::string &path, const uint64_t z, const uint64_t rows, const unsigned seed, const uint64_t Y = ::Y, const bool noise = false, const int level = 1, const uint64_t but = ~(uint64_t)0){
    File f{path, std::vector<uint16_t>(X*Y*z)};
    std::mt19937 r(seed);
    TIFF* const t = TIFFOpen(path.c_str(), "w");
    bool ok = t != nullptr;
    for(uint64_t s = 0; ok && s < z; s++){
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X); TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y); TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
        TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD); TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK); TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)rows);
        TIFFSetField(t, TIFFTAG_ZSTD_LEVEL, level);
        for(uint64_t q = 0; q < Y/rows; q++){
            uint16_t* const p = f.v.data() + (s*Y + q*rows)*X;
            for(uint64_t i = 0; i < rows*X; i++) p[i] = (uint16_t)(noise && s*(Y/rows) + q != but ? r() & (level > 1 ? 15 : 4095) : (r() & 7) ? i%50 + s : r() & 255);
            ok = TIFFWriteEncodedStrip(t, (uint32_t)q, p, (tmsize_t)(rows*X*2)) >= 0 && ok;
        }
        ok = TIFFWriteDirectory(t) && ok;
    }
    if(t) TIFFClose(t);
    if(!ok){ std::printf("FAIL no file\n"); std::exit(1); }
    return f;
}
int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    void* const lib = dlopen("libcuda.so.1", RTLD_NOW);
    void* const nv = dlopen(std::getenv("CPPTIFF_NVCOMP_LIBRARY"), RTLD_NOW);
    auto fn = [&](void* l, const char* n){ void* const p = l ? dlsym(l, n) : nullptr; if(!p){ std::printf("FAIL no stand-in's %s\n", n); std::exit(1); } return p; };
    const auto setFree = (void(*)(uint64_t))fn(lib, "fake_free");
    const auto mapped = (uint64_t(*)())fn(lib, "fake_mappedbytes");
    const auto refused = (long(*)())fn(lib, "fake_refused"), ranges = (long(*)())fn(lib, "fake_ranges"), maps = (long(*)())fn(lib, "fake_maps"), mapCalls = (long(*)())fn(lib, "fake_mapcalls");
    const auto busyUnmaps = (long(*)())fn(lib, "fake_unmapsbusy"), strays = (long(*)())fn(lib, "fake_strays");
    const auto refuse = (void(*)(long, int))fn(lib, "fake_refusemap");
    const auto hang = (void(*)(int))fn(lib, "fake_hang"), late = (void(*)(int))fn(lib, "fake_late");
    const auto allBusy = (void(*)())fn(lib, "fake_allbusy"), reset = (void(*)())fn(lib, "fake_reset");
    const auto take = (int(*)(Ptr*, size_t))fn(lib, "cuMemAlloc_v2");
    const auto retain = (int(*)(void**, int))fn(lib, "cuDevicePrimaryCtxRetain");
    const auto setCtx = (int(*)(void*))fn(lib, "cuCtxSetCurrent");
    const auto clearBatches = (void(*)(int))fn(nv, "fake_batchesclear");
    const auto slow = (long(*)(long))fn(lib, "fake_slowcreate");
    const auto placedAround = (size_t(*)(size_t, size_t*, size_t*))fn(nv, "fake_placedaround");
    std::string why;
    if(!gpuReadTiffAvailable(why)){ std::printf("FAIL the stand-in driver was not taken: %s\n", why.c_str()); return 1; }
    void* ctx = nullptr;
    retain(&ctx, 0);
    setCtx(ctx);
    late(1);
    // (room: 0, as soon as a strip was followed; else once enough was)
    auto hook = [&](const bool atOnce){ setenv("CPPTIFF_GPU_TEST_FAIL", atOnce ? "gaps:0,room:0" : "gaps:0", 1); };
    hook(true);
    struct Went { bool ok = false, wrongTold = false, cpu = false; size_t followed = 0, strips = 0, farthest = 0, least = 0; uint64_t limit = 0; long maps = 0, refused = 0; std::string way, err; };
    auto output = [&](const size_t n){ Ptr p = 0; setFree(ease); if(take(&p, n)){ std::printf("FAIL no output\n"); std::exit(1); } return p; };
    auto read = [&](const File &f, const Ptr out, const int threads, GpuTiffScratch* s = nullptr, const File* const also = nullptr, void* const stream = nullptr){
        Went w;
        std::memset((void*)out, 1, f.v.size()*2);
        maps(); refused();
        clearBatches(1);
        const std::string log = dir + "/line.txt";
        std::fflush(stderr);
        const int was = dup(2), to = open(log.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        dup2(to, 2);
        setenv("CPPTIFF_GPU_PROFILE", "1", 1);
        // (also: another file in the same call, its values right behind)
        const Ptr behind = out + f.v.size()*2;
        std::vector<GpuTiffRead> both{GpuTiffRead{f.path, {}, (void*)(uintptr_t)out}};
        if(also) both.push_back(GpuTiffRead{also->path, {}, (void*)(uintptr_t)behind});
        w.ok = gpuReadTiff(both, false, stream, threads, w.err, s) == 0;
        unsetenv("CPPTIFF_GPU_PROFILE");
        std::fflush(stderr);
        dup2(was, 2);
        close(was);
        close(to);
        w.maps = maps();
        w.refused = refused();
        if(w.ok && (std::memcmp((void*)out, f.v.data(), f.v.size()*2) || (also && std::memcmp((void*)behind, also->v.data(), also->v.size()*2)))){ w.ok = false; w.err = "WRONG VALUES"; }
        std::string text;
        if(FILE* q = std::fopen(log.c_str(), "r")){ char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, q))) text.append(b, n); std::fclose(q); }
        // (what each strip's check was told, by place, beside what lies around the strips that nvCOMP was given, by address: compared where the counts agree, parts being checked in turn)
        struct Place { size_t front, behind, own; };
        std::vector<Place> told, has;
        for(size_t l = 0; (l = text.find("cpptiff test hook gaps: ", l)) != std::string::npos; l++){
            size_t behind = 0, front = 0, own = 0;
            if(std::sscanf(text.c_str() + l + 24, "%zu behind, %zu in front, %zu decoded", &behind, &front, &own) == 3){ told.push_back({front, behind, own}); w.farthest = std::max(w.farthest, behind); }
            else w.followed += !text.compare(l + 24, 8, "followed");
        }
        for(size_t i = 0, front = 0, own = 0; const size_t on = placedAround(i, &front, &own); i++) has.push_back({front, on, own});
        // (least: the least that there was behind the start of any strip as nvCOMP was given it)
        for(const auto &h : has) w.least = &h == &has[0] ? h.behind : std::min(w.least, h.behind);
        clearBatches(0);
        w.strips = told.size();
        // (each strip told of no more than one of the places of a strip of its size has, a place taken once: from the most behind on, the place with the least in front that will do)
        const auto less = [](const Place &a, const Place &b){ return a.behind > b.behind; };
        std::sort(told.begin(), told.end(), less);
        if(told.size() == has.size()) for(const auto &t : told){
            size_t best = has.size();
            for(size_t k = 0; k < has.size(); k++) if(has[k].own == t.own && has[k].behind >= t.behind && has[k].front >= t.front && (best == has.size() || has[k].front < has[best].front)) best = k;
            if(best == has.size()){ w.wrongTold = true; break; }
            has.erase(has.begin() + (long)best);
        }
        auto in = [&](const char* q){ return text.find(q) != std::string::npos; };
        w.way = in("two parts at a time") ? "two" : in("one part at a time") ? "one" : in("strips decoded on the host and placed") ? "cpu" : in("room by the count") ? "whole" : "room";
        w.cpu = in("read on the CPU instead") && !in("; 0 read on the CPU instead");
        const size_t b = text.find("batches: "), most = text.find("parts of at most ");
        w.limit = most == std::string::npos ? 0 : std::strtoull(text.c_str() + most + 17, nullptr, 10);
        if(b != std::string::npos) w.way += ", " + std::to_string(std::atoi(text.c_str() + b + 9)) + " parts";
        return w;
    };
    auto shown = [](const Went &w){ return ": " + std::to_string(w.followed) + " of " + std::to_string(w.strips) + " strips followed, up to " + std::to_string(w.farthest >> 20) + " MiB behind one, " + std::to_string(w.maps) + " pieces mapped, " + w.way + (w.wrongTold ? ", TOLD OF MORE ROOM THAN THERE IS " : " ") + w.err.substr(0, 200); };
    auto fine = [](const Went &w){ return w.ok && !w.wrongTold; };
    // (stays: what must stay mapped for good, that of work never seen to end in a context that was reset)
    uint64_t stays = 0;
    long staysRanges = 0;
    auto clean = [&](){ gpuReleaseTiffBuffers(); return mapped() == stays && ranges() == staysRanges && !busyUnmaps() && !strays(); };
    // (a context in which nothing was followed yet)
    auto anew = [&](){ clean(); reset(); return output(64*MiB); };
    if(std::getenv("ROOM_NEVER")){
        static const auto unmapsAtEnd = (long(*)())fn(lib, "fake_unmaps");
        // (after everything registered later, the library's among it)
        std::atexit([]{ std::printf("AT THE END %ld unmapped\n", unmapsAtEnd()); });
        setenv("ROOM_LAST", "1", 1);
    }
    const bool onlyLoops = std::getenv("ROOM_LOOPS") != nullptr || std::getenv("ROOM_NEVER") != nullptr;
    const std::string p = dir + "/gpuroom_";
    const File cam = make(p + "cam.tif", 16, 512, 7), small = make(p + "small.tif", 2, 64, 8), more = make(p + "more.tif", 48, 128, 9);
    Ptr out = output(64*MiB);
    if(std::getenv("ROOM_CHECK")){
        // (in both the second read makes the first buffer with room. R27's process:)
        read(cam, out, 2);
        if(!std::strcmp(std::getenv("ROOM_CHECK"), "27")){
            void* mine = nullptr;
            ((int(*)(void**, unsigned))fn(lib, "cuStreamCreate"))(&mine, 1);
            ((void(*)(int))fn(lib, "fake_oneline"))(1);
            ((void(*)(void*, double, Ptr, size_t, int))fn(lib, "fake_kernel"))(mine, 1500, 0, 0, 0);
            const auto t0 = std::chrono::steady_clock::now();
            const Went w = read(cam, out, 2, nullptr, nullptr, mine);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const Went v = read(cam, out, 2, nullptr, nullptr, mine);
            const bool well = fine(w) && w.maps && sec > 1.4 && fine(v) && !v.followed && !v.maps && clean() && !mapped();
            std::printf("CHECK the first buffer behind 1.5 s of the program's own work, a limit of 0.5 s: made, after %.2f s; the next read%s; all back\n", sec, shown(v).c_str());
            return !well;
        }
        // (R26's: its check never ends)
        hang(1);
        const auto t0 = std::chrono::steady_clock::now();
        const Went w = read(cam, out, 2);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const uint64_t held = mapped();
        hang(0);
        const Went u = read(cam, out, 2), v = read(cam, out, 2);
        gpuReleaseTiffBuffers();
        const bool well = !w.ok && w.err.find("within CPPTIFF_GPU_TIMEOUT (0.5 s)") != std::string::npos && sec > 0.95 && sec < 2 && held && fine(u) && fine(v) && v.followed && !v.maps && mapped() == held && !busyUnmaps();
        std::printf("CHECK work that never ends from the first buffer's check on, a limit of 0.5 s: given up after %.2f s, %llu MiB kept for good; then reads with plain buffers%s%s\n", sec, (unsigned long long)(held >> 20), shown(u).c_str(), shown(v).c_str());
        return !well;
    }

    if(!onlyLoops){
    // (R12's reads, first of all: the check is made once a process. Both reads have buffers to make)
    bool otherMeanwhile = false, checkMeanwhile = false;
    {
        const auto slowOver = (int(*)())fn(lib, "fake_slowover");
        const Ptr other = output(64*MiB);
        read(cam, out, 2);
        const auto slowCheck = (long(*)(long))fn(lib, "fake_slowcheck");
        const auto checkStarted = (int(*)())fn(lib, "fake_checkstarted"), checkOver = (int(*)())fn(lib, "fake_checkover");
        slow(800);
        slowCheck(1500);
        std::atomic<bool> bad{false};
        std::thread first([&]{ setCtx(ctx); std::string err; if(gpuReadTiff({GpuTiffRead{more.path, {}, (void*)(uintptr_t)out}}, false, nullptr, 1, err, nullptr)) bad = true; });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        std::string err;
        if(gpuReadTiff({GpuTiffRead{more.path, {}, (void*)(uintptr_t)other}}, false, nullptr, 1, err, nullptr)) bad = true;
        const bool meanwhile = !slowOver();
        for(int i = 0; i < 5000 && !checkStarted(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool started = checkStarted() && !checkOver();
        const uint64_t before = mapped();
        for(int k = 0; k < 2; k++){
            if(gpuReadTiff({GpuTiffRead{more.path, {}, (void*)(uintptr_t)other}}, false, nullptr, 1, err, nullptr)) bad = true;
            gpuReleaseTiffBuffers();
        }
        // (its memory is there still: a release does not touch it)
        checkMeanwhile = started && !checkOver() && before && mapped() == before;
        first.join();
        otherMeanwhile = !slow(0) && slowOver() && !bad && meanwhile;
        checkMeanwhile = checkMeanwhile && !slowCheck(0) && checkOver() && !bad;
        out = anew();
    }
    // R1
    {
        const Went a = read(cam, out, 2), b = read(cam, out, 2), c = read(cam, out, 2);
        check(fine(a) && a.followed && !a.maps, "R1 the first read" + shown(a));
        check(fine(b) && b.maps && b.followed < a.followed, "R1 the second" + shown(b));
        check(fine(c) && !c.maps && !c.followed && c.farthest >= 256*MiB, "R1 the third" + shown(c));
        check(mapped() > 32*MiB, "R1 mapped memory held: " + std::to_string(mapped() >> 20) + " MiB");
        const Went d = read(more, out, 2), e = read(more, out, 2);
        check(fine(d) && fine(e) && e.followed <= d.followed, "R1 a bigger one, twice" + shown(d) + shown(e));
        check(clean(), "R1 all of it back when released, nothing unmapped beside work");
        const Went g = read(cam, out, 2), h = read(cam, out, 2);
        check(fine(g) && g.maps && fine(h) && !h.followed && !h.maps, "R1 right after a release, twice" + shown(g) + shown(h));
        out = anew();
        setenv("CPPTIFF_GPU_ROOM", "0", 1);
        mapCalls();
        bool same = true;
        for(int i = 0; i < 3; i++){ const Went w = read(cam, out, 2); same = same && fine(w) && w.followed && w.farthest < 256*MiB; }
        check(same && !mapCalls(), "R1 CPPTIFF_GPU_ROOM=0: followed each time, none of the calls made");
        setenv("CPPTIFF_GPU_ROOM", "64", 1);
        read(cam, out, 2);
        const Went w = read(cam, out, 2);
        check(fine(w) && w.maps && mapped(), "R1 CPPTIFF_GPU_ROOM=64" + shown(w));
        unsetenv("CPPTIFF_GPU_ROOM");
    }
    // R21 (level 16)
    {
        const File again = make(p + "again.tif", 24, 512, 15, ::Y, false, 16);
        out = anew();
        bool all = true;
        Went w{};
        for(int i = 0; i < 4; i++){ w = read(again, out, 2); all = all && fine(w); }
        check(all && mapped() && !w.maps && !w.followed, "R21 strips of a higher level, four times: with the room, and none followed" + shown(w));
        check(clean(), "R21 all back");
        unlink(again.path.c_str());
    }
    // R24 (level 16, 40 MiB, with room of 256 MiB; what is behind the buffer's strips grows with their number, by 80 KiB each. zstd's version and the numbers drawn are fixed, so
    // the strips are the same everywhere)
    {
        const File far = make(p + "far.tif", 1, 20480, 18, 20480, false, 16);
        bool right = true;
        std::string seen;
        for(const int n : {459, 480}){
            const File few = make(p + "few.tif", n, 32, 19, 32);
            clean();
            reset();
            const Ptr o = output(80*MiB);
            setenv("CPPTIFF_GPU_ROOM", "256", 1);
            setenv("CPPTIFF_GPU_TEST_FAIL", "gaps:0,roomnow:0", 1);
            const Went w = read(far, o, 2, nullptr, &few);
            right = right && fine(w) && (n == 459 ? w.followed == 1 && !w.maps : !w.followed && w.maps);
            seen += shown(w) + ";";
            right = clean() && right;
            unlink(few.path.c_str());
        }
        // (two such strips and room for both, but for a little of the second's: that one is followed, and the room made for the first)
        const File two = make(p + "two.tif", 2, 20480, 18, 20480, false, 16);
        for(const int n : {648, 669}){
            const File few = make(p + "few.tif", n, 32, 19, 32);
            clean();
            reset();
            const Ptr o = output(140*MiB);
            setenv("CPPTIFF_GPU_ROOM", "256", 1);
            setenv("CPPTIFF_GPU_TEST_FAIL", "gaps:0,roomnow:0", 1);
            const Went w = read(two, o, 2, nullptr, &few);
            right = right && fine(w) && w.maps && w.followed == (n == 648);
            seen += " two and " + std::to_string(n) + shown(w) + ";";
            right = clean() && right;
            unlink(few.path.c_str());
        }
        unlink(two.path.c_str());
        unsetenv("CPPTIFF_GPU_ROOM");
        hook(true);
        check(right, "R24 a big strip with 459 small ones behind it, for which the room is just too short, and with 480" + seen);
        unlink(far.path.c_str());
        out = anew();
    }
    // R22 (many small strips, and a big one behind them, which is followed. 5 threads, and as many CPUs, whatever the machine has)
    {
        const File many = make(p + "halves.tif", 160, 32, 16), last = make(p + "last.tif", 1, 4096, 17, 4096);
        reset();
        const Ptr o = output(168*MiB);
        const uint64_t halves = (84 + 8)*MiB;      // (cut behind the strip that reaches half)
        std::string seen;
        long made = 0;
        bool right = true;
        for(int i = 0; i < 8; i++){
            setenv("CPPTIFF_GPU_TEST_FAIL", "gaps:0,room:0,halfcpus:5", 1);
            // (cut in halves; then plenty, with which the held halves stay and the room is made; as at first; and next to none)
            if(i == 0 || i == 4) setFree(8*168*MiB);
            if(i == 2) setFree(ease);
            if(i == 6) setFree(40*MiB);
            const Went w = read(many, o, 5, nullptr, &last);
            made += w.maps;
            right = right && (i == 2 || i == 3 || !w.maps) && fine(w) && !w.cpu && w.limit >= halves && w.limit < halves + 2*MiB && w.way == "room, 2 parts" && (w.followed != 0) == (i < 2);
            seen += shown(w) + ", at most " + std::to_string(w.limit >> 20) + " MiB a part;";
        }
        hook(true);
        check(right && made && mapped(), "R22 168 MiB in two halves, eight reads, two each with 1344 MiB free, with plenty, with 1344 and with 40" + seen);
        check(clean(), "R22 all back");
        unlink(many.path.c_str());
        unlink(last.path.c_str());
        out = anew();
    }
    // R23
    {
        const char* const now = "gaps:0,roomnow:0";
        out = anew();
        setenv("CPPTIFF_GPU_TEST_FAIL", now, 1);
        const Went a = read(cam, out, 2), b = read(cam, out, 2);
        check(fine(a) && a.maps && !a.followed && a.farthest < 256*MiB && a.least >= 256*MiB && fine(b) && !b.maps && !b.followed && b.farthest >= 256*MiB, "R23 the first read and the second" + shown(a) + shown(b));
        check(clean(), "R23 all back");
        // (the limit of a part is an eighth of the free memory, of which the block behind the room takes 16 MiB from the second read on)
        std::string wrong;
        int looked = 0, roomed = 0;
        for(const File* f : {&cam, &more}) for(uint64_t mb = 20; mb <= 1400; mb += mb < 200 ? 20 : 100){
            Went w[2][2];
            bool right = true;
            for(const bool room : {false, true}){
                out = anew();
                setenv("CPPTIFF_GPU_ROOM", room ? "2048" : "0", 1);
                setenv("CPPTIFF_GPU_TEST_FAIL", now, 1);
                setFree(mb*MiB);
                for(int i = 0; i < 2; i++){ w[room][i] = read(*f, out, 2); right = right && fine(w[room][i]); }
                right = clean() && right;
            }
            roomed += w[1][0].maps > 0;
            looked++;
            for(int i = 0; i < 2; i++) right = right && w[0][i].way == w[1][i].way && w[0][i].limit >= w[1][i].limit && w[0][i].limit - w[1][i].limit <= (i ? 2*MiB : 0);
            if(!right) for(const bool room : {false, true}) for(int i = 0; i < 2; i++) wrong += "\n     " + std::to_string(mb) + (room ? " with" : " without") + shown(w[room][i]) + ", at most " + std::to_string(w[room][i].limit) + w[room][i].err;
        }
        unsetenv("CPPTIFF_GPU_ROOM");
        check(wrong.empty() && roomed > 4 && roomed < looked, "R23 " + std::to_string(looked) + " amounts of free memory, a first read and a second, the room made in " + std::to_string(roomed) + " first reads" + (wrong.empty() ? "" : ". NOT ALIKE" + wrong.substr(0, 3000)));
        bool right = true, all = false;
        int followed = 0;
        long n = 0;
        for(; n < 400 && !all; n++){
            out = anew();
            setenv("CPPTIFF_GPU_TEST_FAIL", now, 1);
            refuse(n, 2);
            const Went w = read(cam, out, 2);
            refuse(-1, 0);
            followed += w.followed != 0;
            // (each such call done, and none refused)
            all = w.maps >= 17 && !w.followed && n > 60;
            right = right && fine(w) && !w.cpu && w.way == a.way && (w.followed || w.maps) && clean();
        }
        check(right && all && followed > 20, "R23 " + std::to_string(n) + " calls refused in turn: the strips followed in " + std::to_string(followed) + " reads, no other way and all back in each");
        // (a strip of 16 MiB in 2 million sequences, one thread: 17 ms, reckoned. Then as if the last making had taken 100 ms. The times measured here are never what decides)
        const File dense = make(p + "dense.tif", 1, 8192, 23, 8192, true, 3);
        for(const int k : {0, 1, 2}){
            out = anew();
            setenv("CPPTIFF_GPU_TEST_FAIL", k < 2 ? "gaps:0,roomtook:0" : "gaps:0,roomtook:100", 1);
            const Went w = read(k ? dense : small, out, 1);
            check(fine(w) && (k == 1 ? w.maps && !w.followed : !w.maps && w.followed), std::string("R23 by the time reckoned, ") + (k ? "many sequences" : "few sequences") + (k == 2 ? ", on a machine where it takes long" : "") + shown(w));
        }
        unlink(dense.path.c_str());
        clean();
        out = anew();
        hook(true);
    }
    // R23 (what such a making reckons with)
    {
        const char* const now = "gaps:0,roomnow:0,roomtook:0";
        // (two strips of 2 MiB in many sequences, both followed, which is reckoned 4.3 ms for one thread, more than the 2.4 ms that checking and making the room are
        // reckoned to take, though less than the 6 ms after which later reads make it: made; by two threads half of that: followed)
        const File both = make(p + "both.tif", 1, 1024, 24, 2048, true, 3);
        out = anew();
        setenv("CPPTIFF_GPU_TEST_FAIL", "gaps:0,roomtook:0", 1);
        const Went two = read(both, out, 2);
        out = anew();
        setenv("CPPTIFF_GPU_TEST_FAIL", "gaps:0,roomtook:0", 1);
        const Went one = read(both, out, 1);
        check(fine(two) && two.followed == 2 && !two.maps && fine(one) && !one.followed && one.maps, "R23 by the time reckoned, first reads by two threads and by one" + shown(two) + shown(one));
        clean();
        unlink(both.path.c_str());
        // (the least free memory with which a context's first read makes the room: the part's buffers, three times that beside them, the block four times over, and what nvCOMP's
        // start takes, 38 MiB at least)
        const auto used = (uint64_t(*)())fn(lib, "fake_used");
        out = anew();
        setenv("CPPTIFF_GPU_ROOM", "0", 1);
        const uint64_t before = used();
        read(cam, out, 2);
        const uint64_t part = (used() - before)/MiB;
        unsetenv("CPPTIFF_GPU_ROOM");
        uint64_t lo = 40, hi = 3000;
        while(hi - lo > 2){
            const uint64_t mid = (lo + hi)/2;
            out = anew();
            setenv("CPPTIFF_GPU_TEST_FAIL", now, 1);
            setFree(mid*MiB);
            (read(cam, out, 2).maps ? hi : lo) = mid;
        }
        check(hi >= 4*part + 64 + 34 && hi < 4*part + 64 + 200, "R23 made in a context's first read with at least " + std::to_string(hi) + " MiB free, its buffers " + std::to_string(part) + " MiB");
        // (made in a read whose other buffers were there: what is free is asked again as it ends, so that the next one has the parts that it has without the room, but for its block)
        Went w[2][3];
        for(const bool room : {false, true}){
            out = anew();
            setFree(1500*MiB);
            for(int i = 0; i < 3; i++){
                setenv("CPPTIFF_GPU_ROOM", room && i ? "2048" : "0", 1);
                setenv("CPPTIFF_GPU_TEST_FAIL", now, 1);
                w[room][i] = read(cam, out, 2);
            }
        }
        unsetenv("CPPTIFF_GPU_ROOM");
        check(fine(w[1][1]) && w[1][1].maps && !w[1][1].followed && fine(w[1][2]) && w[0][2].limit >= w[1][2].limit && w[0][2].limit - w[1][2].limit <= 2*MiB,
              "R23 made in a second read, and the parts of the third: at most " + std::to_string(w[0][2].limit) + " without the room and " + std::to_string(w[1][2].limit) + " with it" + shown(w[1][1]) + shown(w[1][2]));
        clean();
        out = anew();
        hook(true);
    }
    // R2
    {
        // (in a new context with one thread, and twice with two, which take half as long, and right after a release, as a program calls that gives the memory back between its reads)
        std::string at;
        int first[4] = {-1, -1, -1, -1}, alone[2] = {-1, -1};
        for(int k = 0; k < 4; k++){
            if(k < 3) out = anew();
            else gpuReleaseTiffBuffers();
            hook(false);
            for(int i = 0; i < 40 && first[k] < 0; i++){ const Went w = read(cam, out, k ? 2 : 1); if(!fine(w)) break; if(w.maps) first[k] = i; }
            at += " " + std::to_string(first[k]);
        }
        // (one strip of 16 to follow a read: one thread's time, however many there are)
        const File single = make(p + "one.tif", 16, 512, 11, ::Y, true, 1, 15);
        size_t one[2] = {0, 0};
        for(int k = 0; k < 2; k++){
            out = anew();
            hook(false);
            int at1 = -1;
            for(int i = 0; i < 200 && at1 < 0; i++){ const Went w = read(single, out, k ? 2 : 1); if(!fine(w)) break; if(!i) one[k] = w.followed; if(w.maps) at1 = i; }
            alone[k] = at1;
        }
        check(one[0] == 1 && one[1] == 1 && alone[0] > first[0] && alone[0] == alone[1], "R2 where one strip a read is followed, with one thread and with two: at read " + std::to_string(alone[0]) + " and " + std::to_string(alone[1]) + ", " + std::to_string(one[0]) + " and " + std::to_string(one[1]) + " followed in the first");
        check(first[0] > 1 && first[1] == first[2] && std::abs(first[1] - 2*first[0]) <= 1 && first[3] > 0 && first[3] <= first[1] + 1, "R2 room is made at read" + at);
        hook(true);
    }
    // R3
    if(!std::getenv("ROOM_QUICK")){
        std::string wrong;
        int looked = 0, roomed = 0;
        for(const File* f : {&small, &cam, &more}) for(uint64_t mb = 2; mb <= 700; mb += mb < 150 ? 12 : 75) for(const bool shortLater : {false, true}){
            std::string how[2];
            for(const bool room : {false, true}){
                out = anew();
                setenv("CPPTIFF_GPU_ROOM", room ? "2048" : "0", 1);
                if(!shortLater) setFree(mb*MiB);
                for(int i = 0; i < 4; i++){
                    if(shortLater && i == 2){ setFree(mb*MiB); }
                    const Went w = read(*f, out, 2);
                    if(room) roomed += w.maps > 0;
                    if(w.wrongTold || w.err == "WRONG VALUES") how[room] += " WRONG";
                    how[room] += " [" + w.way + (w.ok ? "" : " " + w.err) + "]";
                }
                if(!clean()) how[room] += " NOT CLEAN";
            }
            looked++;
            if(how[0] != how[1] || how[1].find("WRONG") != std::string::npos || how[1].find("NOT CLEAN") != std::string::npos) wrong += "\n     " + f->path.substr(f->path.rfind('_') + 1) + " " + std::to_string(mb) + (shortLater ? " later" : "") + ": without" + how[0].substr(0, 400) + "\n       with" + how[1].substr(0, 400);
        }
        unsetenv("CPPTIFF_GPU_ROOM");
        check(wrong.empty() && roomed > 20, "R3 " + std::to_string(looked) + " amounts of free memory, four reads each, room made in " + std::to_string(roomed) + " reads" + (wrong.empty() ? "" : ". NOT ALIKE" + wrong.substr(0, 3000)));
    }
    // (what each read did and what it leaves, the room's own block and calls apart)
    {
        struct Took { Went w; uint64_t held = 0, block = 0; long calls = 0, own = 0, asks = 0; };
        const auto drv = (long(*)())fn(lib, "fake_drivercalls"), asks = (long(*)())fn(lib, "fake_queries");
        const auto onDevice = (uint64_t(*)())fn(lib, "fake_used");
        std::string wrong;
        int looked = 0, roomed = 0, tight = 0;
        long callsLess = 0, callsMore = 0, heldMore = 0;
        for(const File* f : {&small, &cam, &more}){
            std::vector<uint64_t> amounts;
            for(uint64_t mb = 2; mb <= 1800; mb += mb < 160 ? 8 : 20) amounts.push_back(mb);
            std::vector<Took> took[2];
            for(const bool room : {false, true}){
                out = anew();
                setenv("CPPTIFF_GPU_ROOM", room ? "2048" : "0", 1);
                read(*f, out, 2);
                for(const uint64_t mb : amounts){
                    setFree(ease);
                    gpuReleaseTiffBuffers();
                    setFree(mb*MiB);
                    const uint64_t was = onDevice();
                    drv(); asks(); mapCalls();
                    Took t;
                    t.w = read(*f, out, 2);
                    t.own = mapCalls();
                    t.calls = drv() - t.own;
                    t.asks = asks();
                    t.held = onDevice() - std::min(was, onDevice());
                    took[room].push_back(t);
                }
                setFree(ease);
                if(!clean()) wrong += " NOT CLEAN";
            }
            for(size_t i = 0; i < amounts.size(); i++){
                const Took &a = took[0][i], &b = took[1][i];
                const bool made = b.w.maps > 0;
                looked++;
                roomed += made;
                tight += !made;
                const long more_ = b.calls - a.calls, held = (long)(b.held >> 20) - (long)(a.held >> 20);
                if(made){ callsLess = std::min(callsLess, more_); callsMore = std::max(callsMore, more_); heldMore = std::max(heldMore, held); }
                // (without the room made: nothing else either than a question for the free memory and what goes before it, and as much held)
                const bool same = a.w.way == b.w.way && a.w.ok == b.w.ok && a.w.err == b.w.err && !b.w.wrongTold && !a.w.wrongTold && a.w.refused == b.w.refused && (made ? held >= 0 && held <= 40 : !held) && more_ >= 0 && more_ <= 12;
                if(!same) wrong += "\n     " + f->path.substr(f->path.rfind('_') + 1) + " " + std::to_string(amounts[i]) + ": without [" + a.w.way + " " + a.w.err.substr(0, 80) + ", " + std::to_string(a.calls) + " calls, " + std::to_string(a.w.refused) + " refused, " + std::to_string(a.held >> 20) + " MiB held] with [" + b.w.way + " " + b.w.err.substr(0, 80) + ", " + std::to_string(b.calls) + "+" + std::to_string(b.own) + " calls, " + std::to_string(b.w.refused) + " refused, " + std::to_string(b.held >> 20) + " MiB held, " + std::to_string(b.w.maps) + " mapped, " + std::to_string(b.w.followed) + " followed]";
            }
        }
        unsetenv("CPPTIFF_GPU_ROOM");
        check(wrong.empty() && roomed > 40, "R3 " + std::to_string(looked) + " amounts of free memory, all released before each read: room made in " + std::to_string(roomed) + " reads, not in " + std::to_string(tight) + "; where made " + std::to_string(callsLess) + " to " + std::to_string(callsMore) + " driver calls more beside its own, up to " + std::to_string(heldMore) + " MiB more held" + (wrong.empty() ? "" : ". NOT ALIKE" + wrong.substr(0, 6000)));
    }
    // R25
    {
        const auto onDevice = (uint64_t(*)())fn(lib, "fake_used");
        out = anew();
        const Went first = read(small, out, 1);
        const uint64_t was = onDevice();
        const Went second = read(small, out, 1);
        const uint64_t held = onDevice() - std::min(was, onDevice());
        const Went third = read(small, out, 1);
        check(fine(first) && fine(second) && fine(third) && first.followed && !first.maps && second.maps && !third.maps && !third.followed && held >= 16*MiB && held <= 24*MiB,
              "R25 a file of 2 MiB: " + std::to_string(first.followed) + ", " + std::to_string(second.followed) + " and " + std::to_string(third.followed) + " strips followed, " + std::to_string(second.maps) + " pieces mapped in its second read, " + std::to_string(held >> 20) + " MiB more held");
        check(clean(), "R25 and all of it back");
    }
    // R4
    {
        std::string wrong;
        int tried = 0;
        for(const int code : {2, 1, 801}) for(long k = 0; k < 400; k++){
            out = anew();
            read(cam, out, 2);
            refuse(k, code);
            const Went w = read(cam, out, 2);
            refuse(-1, 0);
            const Went after = read(cam, out, 2);
            // (each such call done, and none refused)
            const bool last = w.maps >= 17 && !w.followed && k > 150;
            const bool ok = fine(w) && fine(after) && clean();
            if(!ok) wrong += " " + std::to_string(k) + "/" + std::to_string(code) + shown(w);
            tried++;
            if(last) break;
        }
        check(wrong.empty(), "R4 " + std::to_string(tried) + " calls refused in turn" + (wrong.empty() ? "" : ". WRONG" + wrong.substr(0, 1500)));
    }
    // R5
    {
        out = anew();
        read(cam, out, 2); read(cam, out, 2);
        const uint64_t was = mapped();
        hang(1);
        allBusy();
        gpuReleaseTiffBuffers();
        const uint64_t during = mapped();
        const long beside = busyUnmaps();
        hang(0);
        check(was && during == was && !beside, "R5 released while the streams have work: " + std::to_string(was >> 20) + " MiB mapped before and " + std::to_string(during >> 20) + " after, " + std::to_string(beside) + " unmapped beside it");
        const Went w = read(cam, out, 2);
        check(fine(w), "R5 a read after it" + shown(w));
        check(clean(), "R5 and all of it back once the work has ended");
    }
    // R6
    {
        out = anew();
        read(cam, out, 2); read(cam, out, 2);
        const uint64_t was = mapped();
        reset();
        out = output(64*MiB);
        const Went w = read(cam, out, 2), v = read(cam, out, 2);
        check(was && fine(w) && fine(v), "R6 reads after a reset" + shown(w) + shown(v));
        check(mapped() <= was, "R6 the reset context's memory let go: " + std::to_string(mapped() >> 20) + " MiB mapped");
        const Went u = read(cam, out, 2);
        check(clean() && fine(u), "R6 all back after it");
        read(cam, out, 2); read(cam, out, 2);
        reset();
        gpuReleaseTiffBuffers();
        out = output(64*MiB);
        const Went x = read(small, out, 2);
        check(fine(x) && clean(), "R6 a release right after a reset, then a read" + shown(x));
    }
    // R7
    {
        out = anew();
        read(cam, out, 2); read(cam, out, 2);
        const Went own = read(cam, out, 2);
        Ptr block = 0;
        take(&block, 256*MiB);
        GpuTiffScratch s;
        s.base = (void*)(uintptr_t)block;
        s.bytes = 256*MiB;
        const Went w = read(cam, out, 2, &s);
        check(fine(own) && !own.followed && fine(w) && w.farthest <= 256*MiB, "R7 in lent memory" + shown(w));
        check(clean(), "R7 all back");
    }
    // R8
    {
        out = anew();
        setenv("CPPTIFF_GPU_TEST_FAIL", "room:0", 1);
        std::vector<Ptr> outs;
        for(int i = 0; i < 4; i++) outs.push_back(output(64*MiB));
        std::atomic<int> bad{0};
        for(int round = 0; round < 3; round++){
            std::vector<std::thread> t;
            for(int i = 0; i < 4; i++) t.emplace_back([&, i]{
                setCtx(ctx);
                for(int k = 0; k < 6; k++){
                    const File &f = (k + i)%3 ? cam : more;
                    std::string err;
                    std::memset((void*)outs[(size_t)i], 1, f.v.size()*2);
                    if(gpuReadTiff({GpuTiffRead{f.path, {}, (void*)(uintptr_t)outs[(size_t)i]}}, false, nullptr, 1, err, nullptr) || std::memcmp((void*)outs[(size_t)i], f.v.data(), f.v.size()*2)) bad++;
                    if(k == 3 && i == 0) gpuReleaseTiffBuffers();
                }
            });
            for(auto &x : t) x.join();
        }
        const uint64_t was = mapped();
        check(!bad && was, "R8 72 reads by four threads, " + std::to_string((int)bad) + " wrong, " + std::to_string(was >> 20) + " MiB mapped");
        check(clean(), "R8 all back");
        hook(true);
    }
    // R9
    {
        out = anew();
        read(cam, out, 2); read(cam, out, 2);
        const uint64_t was = mapped();
        setenv("CPPTIFF_GPU_TIMEOUT", "0.02", 1);
        hang(1);
        const Went w = read(cam, out, 2);
        unsetenv("CPPTIFF_GPU_TIMEOUT");
        gpuReleaseTiffBuffers();
        const uint64_t during = mapped();
        const long beside = busyUnmaps();
        hang(0);
        check(!w.ok && was && during >= was && !beside, "R9 a read given up: " + std::to_string(was >> 20) + " MiB mapped before and " + std::to_string(during >> 20) + " after a release, " + std::to_string(beside) + " unmapped beside its work" + shown(w));
        const Went v = read(cam, out, 2), u = read(cam, out, 2);
        check(fine(v) && fine(u) && clean(), "R9 reads after it, and all back" + shown(v) + shown(u));
        const Went x = read(cam, out, 2), y = read(cam, out, 2);
        check(fine(x) && fine(y) && y.followed && !x.maps && !y.maps, "R9 no room made any more where work was ever given up" + shown(x) + shown(y));
    }
    // R10
    {
        int ended = 0, wrong = 0;
        for(int k = 0; k < 60; k++){
            out = anew();
            read(cam, out, 2); read(cam, out, 2);
            std::thread t([&]{
                setCtx(ctx);
                for(int i = 0; i < 4; i++){
                    std::string err;
                    std::memset((void*)out, 1, cam.v.size()*2);
                    if(gpuReadTiff({GpuTiffRead{cam.path, {}, (void*)(uintptr_t)out}}, false, nullptr, 1, err, nullptr)) ended++;
                    else wrong += std::memcmp((void*)out, cam.v.data(), cam.v.size()*2) != 0;
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(k%30));
            for(int i = 0; i < 20; i++) gpuReleaseTiffBuffers();
            t.join();
        }
        check(!wrong && !ended && clean(), "R10 released 20 times beside a thread that reads, 60 times: " + std::to_string(wrong) + " wrong, " + std::to_string(ended) + " failed");
    }
    // R11
    {
        std::string wrong;
        for(const File* f : {&small, &cam, &more}) for(const uint64_t mb : {0, 8, 40, 100}) for(const bool shortFirst : {false, true}){
            std::string how[2];
            for(const bool room : {false, true}){
                out = anew();
                setenv("CPPTIFF_GPU_ROOM", room ? "2048" : "0", 1);
                read(*f, out, 2); read(*f, out, 2); read(*f, out, 2);
                // (a read short of memory between: the bigger file, for which there is no room)
                if(shortFirst){ setFree(60*MiB); read(more, out, 2); }
                setFree(mb*MiB);
                for(int i = 0; i < 2; i++){ const Went w = read(*f, out, 2); how[room] += " [" + w.way + (w.wrongTold ? " WRONG" : "") + (w.ok ? "" : " " + w.err) + ", " + std::to_string(w.refused) + " refused]"; }
                if(!clean()) how[room] += " NOT CLEAN";
            }
            if(how[0] != how[1] || how[1].find("NOT CLEAN") != std::string::npos) wrong += "\n     " + f->path.substr(f->path.rfind('_') + 1) + " " + std::to_string(mb) + (shortFirst ? " after a short read" : "") + ": without" + how[0].substr(0, 300) + " with" + how[1].substr(0, 300);
        }
        unsetenv("CPPTIFF_GPU_ROOM");
        check(wrong.empty(), "R11 all free memory but 0, 8, 40 or 100 MiB taken between two reads, 24 cases" + (wrong.empty() ? "" : ". NOT ALIKE" + wrong.substr(0, 4000)));
    }
    // R12
    {
        // (their reads came first, see above)
        check(otherMeanwhile, "R12 a first buffer that takes 800 ms to make: another thread's read, with buffers to make, ended before it was made");
        check(checkMeanwhile, "R12 and 1.5 s to check: two reads of another thread with buffers to make, and a release after each, ended before the check did");
    }
    // R26, R27
    for(const int row : {26, 27}){
        const std::string self = "unset CPPTIFF_GPU_PART_MAX_MB; CPPTIFF_GPU_TIMEOUT=0.5 ROOM_CHECK=" + std::to_string(row) + " timeout 60 " + std::string(argv[0]) + " " + dir + " > " + dir + "/check.txt 2>/dev/null";
        const int r = std::system(self.c_str());
        std::string said;
        if(FILE* q = std::fopen((dir + "/check.txt").c_str(), "r")){ char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, q))) said.append(b, n); std::fclose(q); }
        const size_t from = said.find("CHECK ");
        check(!r && from != std::string::npos, "R" + std::to_string(row) + " " + (from == std::string::npos ? "exit " + std::to_string(r) : said.substr(from+6, said.find('\n', from)-from-6)));
    }
    }
    if(!std::getenv("ROOM_LAST"))
    // R13
    {
        const auto notReady = (void(*)(long))fn(lib, "fake_notready");
        const auto onDevice = (uint64_t(*)())fn(lib, "fake_used");
        out = anew();
        read(cam, out, 2); read(cam, out, 2); read(cam, out, 2);
        const uint64_t was = mapped();
        notReady(1000);
        read(cam, out, 2);
        gpuReleaseTiffBuffers();
        check(was && !mapped(), "R13 not ready for 1 ms: released at once, " + std::to_string(was >> 20) + " MiB mapped before and " + std::to_string(mapped() >> 20) + " after");
        // (what the asking adds, by the clock of this program, see clock_gettime: the same whatever the machine does besides)
        uint64_t held = 0;
        bool kept = true, letGo = true;
        double took[2] = {0, 0};
        for(int i = 0; i < 2; i++){
            const bool ready = i & 1;
            read(cam, out, 2); read(cam, out, 2);
            held = mapped();
            if(!ready) notReady(-1);
            ownClock(true);
            const auto t0 = std::chrono::steady_clock::now();
            gpuReleaseTiffBuffers();
            took[ready] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()*1e3;
            ownClock(false);
            if(ready) letGo = letGo && held && !mapped();
            else kept = kept && held && mapped() == held;
            notReady(0);
        }
        check(kept && letGo && took[0] - took[1] > 1 && took[0] - took[1] < 10, "R13 not ready for good: kept, " + std::to_string(held >> 20) + " MiB, after " + std::to_string(took[0]) + " ms, let go in " + std::to_string(took[1]) + " ms when ready");
        check(clean(), "R13 and let go once it is ready");
        std::string wrong;
        int looked = 0;
        for(const File* f : {&cam, &more}) for(uint64_t mb = 20; mb <= 300; mb += 20){
            // (as much taken by others in both, so that what the room's own block holds, and gives back, is the only difference)
            std::string how[2];
            uint64_t held[2] = {0, 0};
            for(const bool room : {false, true}){
                out = anew();
                const uint64_t none = onDevice();
                notReady(1000);
                setenv("CPPTIFF_GPU_ROOM", room ? "2048" : "0", 1);
                read(cam, out, 2); read(cam, out, 2);
                held[room] = onDevice() - none;
                setFree(mb*MiB + held[0] - (room ? std::min(held[1], held[0] + mb*MiB) : held[0]));
                for(int i = 0; i < 2; i++){ const Went w = read(*f, out, 2); how[room] += " [" + w.way + (w.ok ? "" : " " + w.err) + "]"; }
                notReady(0);
                if(!clean()) how[room] += " NOT CLEAN";
            }
            looked++;
            if(how[0] != how[1] || how[1].find("NOT CLEAN") != std::string::npos) wrong += "\n     " + f->path.substr(f->path.rfind('_') + 1) + " " + std::to_string(mb) + ": without" + how[0].substr(0, 300) + " with" + how[1].substr(0, 300);
        }
        unsetenv("CPPTIFF_GPU_ROOM");
        check(wrong.empty(), "R13 the same with short reads after it, " + std::to_string(looked) + " amounts of free memory" + (wrong.empty() ? "" : ". NOT ALIKE" + wrong.substr(0, 4000)));
    }
    if(!std::getenv("ROOM_LAST"))
    // R15
    {
        const File big = make(p + "big.tif", 4, 4096, 11, 4096), wide = make(p + "wide.tif", 64, 128, 12);
        hook(false);
        for(int kind = 0; kind < 4; kind++){
            static const char* const what[4] = {"plenty of memory", "every second short of memory", "every fifth short of memory", "all released after each"};
            out = anew();
            std::string at;
            int made = 0, gone = 0, bad = 0, followed = 0, shorts = 0;
            for(int i = 0; i < 40; i++){
                const bool isShort = kind == 1 ? i%2 == 1 : kind == 2 && i%5 == 4;
                setFree(isShort ? 20*MiB : ease);
                const uint64_t was = mapped();
                const Went w = read(isShort ? wide : big, out, 2);
                bad += !fine(w);
                shorts += isShort && w.way.compare(0, 4, "room") != 0;
                followed += !isShort && w.followed > 0;
                if(w.maps){ made++; at += " " + std::to_string(i); }
                if(kind == 3) gpuReleaseTiffBuffers();
                gone += (was || w.maps) && !mapped();
            }
            // (all released after each: the program's own doing, shown and not judged)
            // (each time that it was let go for want of memory the room is due after twice as much: 12, 24, 48, 96 and 192 ms, 372 in all for a sixth making. Each of the reads
            // that are not short, 32 at the most, follows at most its four strips of 5.2 ms by two threads, reckoned: 336 ms in all, five makings)
            check(!bad && (kind == 3 || made <= (kind ? 5 : 1)) && (kind != 1 || shorts == 20) && (kind != 2 || shorts == 8), std::string("R15 40 reads, ") + what[kind] + ": room made " + std::to_string(made) + " times, at reads" + at + ", let go " + std::to_string(gone) + " times; strips followed in " + std::to_string(followed) + " of the others, " + std::to_string(shorts) + " short");
        }
        hook(true);
    }
    // R16
    if(!std::getenv("ROOM_NEVER")){
        const auto result = (void(*)(long, long, size_t, size_t, size_t, int, long))fn(nv, "fake_result");
        const auto resultBack = (void(*)(int))fn(nv, "fake_resultback");
        const auto outBuffer = (size_t(*)())fn(nv, "fake_outbuffer");
        for(const bool room : {true, false}){
            out = anew();
            setenv("CPPTIFF_GPU_ROOM", room ? "2048" : "0", 1);
            read(cam, out, 2); read(cam, out, 2);
            const Went sound = read(cam, out, 2);
            // (without: the mark alone, at the end of the buffer; with: everything from the strip to 20 MiB on, which is the room's)
            if(!room) resultBack(1);
            result(0, 15, room ? 0 : 16, room ? 20*MiB : 4, 0, 0, -1);
            const Went w = read(cam, out, 2);
            const size_t held = outBuffer();
            result(-1, -1, 0, 0, 0, 0, -1);
            resultBack(0);
            const Went after = read(cam, out, 2);
            check(fine(sound) && !sound.cpu && fine(after) && !after.cpu && (room ? fine(w) && w.cpu : !w.ok && w.err.find("start a new process") != std::string::npos), std::string("R16 the end mark written over, ") + (room ? "with" : "without") + " room: " + (w.ok ? "values right" : w.err.substr(w.err.size() > 90 ? w.err.size() - 90 : 0)) + (w.cpu ? ", read again on the CPU" : "") + ", the buffer " + std::to_string(held >> 20) + " MiB");
        }
        // (and in a buffer made with room in that very read)
        {
            out = anew();
            setenv("CPPTIFF_GPU_ROOM", "2048", 1);
            setenv("CPPTIFF_GPU_TEST_FAIL", "gaps:0,roomnow:0", 1);
            result(0, 15, 0, 20*MiB, 0, 0, -1);
            const Went w = read(cam, out, 2);
            result(-1, -1, 0, 0, 0, 0, -1);
            const Went after = read(cam, out, 2);
            hook(true);
            check(fine(w) && w.cpu && w.maps && fine(after) && !after.cpu, "R16 the end mark written over, the room made in that read" + shown(w));
        }
        unsetenv("CPPTIFF_GPU_ROOM");
        check(clean(), "R16 all back");
    }
    // R18
    if(!std::getenv("ROOM_LAST")){
        // (two slots with room, then none may be made. The first parts have more stored bytes than the slots have held, so that the read asks for the free memory. The third part needs bigger buffers than its slot has, and reads its strips before it makes them: it is told of no
        // room, that of the buffer that its slot had for the first part neither)
        const File two = make(p + "two.tif", 32, 512, 13), one = make(p + "one.tif", 1, 16384, 14, 16384), dense = make(p + "dense.tif", 32, 512, 15, ::Y, true);
        setenv("CPPTIFF_GPU_PART_MAX_MB", "16", 1);
        out = anew();
        const Ptr big = output(128*MiB);
        for(int i = 0; i < 3; i++) read(two, big, 1);
        const uint64_t was = mapped();
        const long wasRanges = ranges();
        setenv("CPPTIFF_GPU_ROOM", "0", 1);
        const Went w = read(dense, big, 1, nullptr, &one);
        unsetenv("CPPTIFF_GPU_ROOM");
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        check(wasRanges == 2 && fine(w) && !w.maps, "R18 a part whose strips are read before its bigger buffers are made, in a slot that had room: " + std::to_string(was >> 20) + " MiB mapped before" + shown(w));
        check(clean(), "R18 all back");
    }
    // R28
    if(!std::getenv("ROOM_LAST")){
        // (the first slot's buffer gets room in a read of one part; then a read in parts of its size with making more room taking too long: the first part's strips are not followed, the second's are)
        const File two = make(p + "two.tif", 32, 512, 13);
        out = anew();
        const Ptr big = output(32*MiB);
        for(int i = 0; i < 3; i++) read(cam, big, 1);
        const long before = ranges();
        setenv("CPPTIFF_GPU_PART_MAX_MB", "16", 1);
        setenv("CPPTIFF_GPU_TEST_FAIL", "gaps:0,roomtook:1000", 1);
        const Went w = read(two, big, 1);
        hook(true);
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        check(before == 1 && fine(w) && !w.maps && ranges() == 1 && w.followed && w.followed < w.strips, "R28 parts in two slots, room around the first one's buffer only, " + std::to_string(before) + " such before" + shown(w));
        check(clean(), "R28 all back");
    }
    // R19 (never: in a process of its own that goes on to its end with such work under way)
    const bool never = std::getenv("ROOM_NEVER") != nullptr;
    if(!std::getenv("ROOM_LAST") || never){
        const auto unmaps = (long(*)())fn(lib, "fake_unmaps");
        const File two = make(p + "two.tif", 32, 512, 13);
        out = anew();
        setenv("CPPTIFF_GPU_PART_MAX_MB", "16", 1);
        for(int i = 0; i < 3; i++) read(two, out, 2);
        const uint64_t was = mapped();
        const long wasRanges = ranges();
        unmaps(); busyUnmaps();
        setenv("CPPTIFF_GPU_TIMEOUT", "0.3", 1);
        hang(1);
        const auto t0 = std::chrono::steady_clock::now();
        const Went w = read(two, out, 2);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        check(wasRanges == 2 && !w.ok && w.err.find("within CPPTIFF_GPU_TIMEOUT (0.3 s)") != std::string::npos && sec < 1.5, "R19 work that never ends, two parts with room under way: given up after " + std::to_string(sec) + " s, " + std::to_string(was >> 20) + " MiB mapped in " + std::to_string(wasRanges) + " ranges");
        // (whatever comes after it: reads, a release, no free memory, another thread, a buffer lent)
        const auto t1 = std::chrono::steady_clock::now();
        int refusedReads = 0;
        auto refusedOne = [&](const Went &x){ refusedReads += !x.ok && x.err.find("still running the work of an earlier call that timed out") != std::string::npos; };
        refusedOne(read(cam, out, 2));
        gpuReleaseTiffBuffers();
        setFree(0);
        refusedOne(read(two, out, 2));
        gpuReleaseTiffBuffers();
        std::thread([&]{ setCtx(ctx); refusedOne(read(small, out, 1)); gpuReleaseTiffBuffers(); }).join();
        setFree(ease);
        const double later = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        const long gone = unmaps(), beside = busyUnmaps();
        check(refusedReads == 3 && later < 1 && mapped() == was && ranges() == wasRanges && !gone && !beside, "R19 after it: " + std::to_string(refusedReads) + " of 3 reads refused at once (" + std::to_string(later) + " s with three releases), " +
              std::to_string(mapped() >> 20) + " MiB mapped in " + std::to_string(ranges()) + " ranges of " + std::to_string(wasRanges) + ", " + std::to_string(gone) + " unmapped");
        if(never){
            // (what the process does on its way out: a handler registered before the library's own runs after them)
            std::fflush(stdout);
            return failures != 0;
        }
        const std::string self = "unset CPPTIFF_GPU_TIMEOUT CPPTIFF_GPU_PART_MAX_MB; ROOM_NEVER=1 timeout 60 " + std::string(argv[0]) + " " + dir + " > " + dir + "/never.txt 2>/dev/null";
        const auto t2 = std::chrono::steady_clock::now();
        const int r = std::system(self.c_str());
        const double ends = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
        std::string said;
        if(FILE* q = std::fopen((dir + "/never.txt").c_str(), "r")){ char b[4096]; size_t n; while((n = std::fread(b, 1, sizeof b, q))) said.append(b, n); std::fclose(q); }
        check(!r && ends < 30 && said.find("AT THE END 0 unmapped") != std::string::npos, "R19 a process with such work ends by itself, nothing unmapped on its way out: " + std::to_string(ends) + " s, exit " + std::to_string(r));
        reset();
        hang(0);
        unsetenv("CPPTIFF_GPU_TIMEOUT");
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        out = output(64*MiB);
        const Went v = read(cam, out, 2);
        gpuReleaseTiffBuffers();
        const uint64_t left = mapped();
        check(fine(v) && left == was && ranges() == wasRanges && !unmaps(), "R19 the context reset, a read and a release after it: " + std::to_string(left >> 20) + " MiB still mapped in " + std::to_string(ranges()) + " ranges" + shown(v));
        stays = left;
        staysRanges = ranges();
        // (a slot beside those, whose work had ended: its buffer goes)
        const Went x = read(cam, out, 2), y = read(cam, out, 2);
        const bool room = y.farthest >= 256*MiB && mapped() > stays;
        reset();
        out = output(64*MiB);
        const Went z = read(small, out, 2);
        check(fine(x) && fine(y) && fine(z) && room && clean(), "R19 and those of the reads after it let go as ever, by a release and by a reset");
        // R20 (four slots with room; B's third part, held till A's work is set aside, needs a bigger buffer than there is memory for)
        setenv("CPPTIFF_GPU_PART_MAX_MB", "16", 1);
        const Ptr otherB = output(128*MiB), otherA = output(64*MiB);
        const File one = make(p + "one.tif", 1, 16384, 14, 16384);
        // (each other's slots with room first)
        for(int i = 0; i < 3; i++){
            std::thread b([&]{ setCtx(ctx); std::string err; gpuReadTiff({GpuTiffRead{two.path, {}, (void*)(uintptr_t)otherB}}, false, nullptr, 1, err, nullptr); });
            read(two, otherA, 1);
            b.join();
        }
        const uint64_t before4 = mapped() - stays;
        const long ranges4 = ranges() - staysRanges;
        const auto holdB = (void(*)(int))fn(lib, "fake_hold");
        const auto heldB = (int(*)())fn(lib, "fake_held");
        std::string errB;
        int rB = -1;
        setenv("CPPTIFF_GPU_TIMEOUT", "3", 1);
        std::thread b([&]{ setCtx(ctx); holdB(1); rB = gpuReadTiff({GpuTiffRead{two.path, {}, (void*)(uintptr_t)otherB}, GpuTiffRead{one.path, {}, (void*)(uintptr_t)(otherB + two.v.size()*2)}}, false, nullptr, 1, errB, nullptr); });
        for(int i = 0; i < 5000 && !heldB(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool atWork = heldB() != 0;
        setenv("CPPTIFF_GPU_TIMEOUT", "0.3", 1);
        unmaps(); busyUnmaps();
        // (only the work on the stream that A takes first, and what waits for that)
        ((void(*)())fn(lib, "fake_onlynext"))();
        hang(1);
        const Went a = read(two, otherA, 1);
        setFree(4*MiB);
        holdB(0);
        b.join();
        const uint64_t after4 = mapped() - stays;
        const long gone4 = unmaps(), beside4 = busyUnmaps();
        check(atWork && ranges4 >= 4 && !a.ok && after4 == before4 && !gone4 && !beside4, "R20 a read short of memory beside another's work that never ends: " + std::to_string(before4 >> 20) + " MiB mapped in " + std::to_string(ranges4) + " ranges before and " +
              std::to_string(after4 >> 20) + " after, " + std::to_string(gone4) + " unmapped; it went " + (rB ? errB.substr(0, 160) : "well"));
        setFree(ease);
        hang(0);
        ((void(*)(void*))fn(lib, "fake_only"))(nullptr);
        unsetenv("CPPTIFF_GPU_TIMEOUT");
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        out = anew();
        check(clean(), "R20 all back once that work has ended");
    }
    // Two reads kept under way in a context that is reset, both with room, and what is mapped then
    const auto hold = (void(*)(int))fn(lib, "fake_hold");
    const auto held = (int(*)())fn(lib, "fake_held");
    struct Kept { std::vector<std::thread> t; std::vector<Ptr> outs; uint64_t mapped = 0; };
    auto keepTwo = [&](Kept &k){
        out = anew();
        for(int i = 0; i < 2; i++) k.outs.push_back(output(64*MiB));
        // (each other's slots with room first)
        for(int round = 0; round < 3; round++){
            for(int i = 0; i < 2; i++) k.t.emplace_back([&, i, round]{
                setCtx(ctx);
                if(round == 2) hold(1);
                std::string err;
                gpuReadTiff({GpuTiffRead{cam.path, {}, (void*)(uintptr_t)k.outs[(size_t)i]}}, false, nullptr, 1, err, nullptr);
            });
            if(round < 2){ for(auto &x : k.t) x.join(); k.t.clear(); }
        }
        for(int i = 0; i < 5000 && !held(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        k.mapped = mapped();
        reset();
        out = output(64*MiB);
    };
    auto letTwo = [&](Kept &k){ hold(0); for(auto &x : k.t) x.join(); };
    // R17
    if(!std::getenv("ROOM_LAST")){
        Kept k;
        keepTwo(k);
        setenv("CPPTIFF_GPU_ROOM", "0", 1);
        const Went w = read(cam, out, 2);
        unsetenv("CPPTIFF_GPU_ROOM");
        const uint64_t during = mapped();
        const Went v = read(cam, out, 2), u = read(cam, out, 2);
        letTwo(k);
        gpuReleaseTiffBuffers();
        const uint64_t left = mapped();
        check(k.mapped >= stays + 48*MiB && fine(w) && during == k.mapped, "R17 a reset beside two reads that hold their buffers: " + std::to_string(k.mapped >> 20) + " MiB mapped before and " + std::to_string(during >> 20) + " after another read" + shown(w));
        check(fine(v) && fine(u) && u.farthest >= 256*MiB && left == k.mapped, "R17 and theirs stay, whose work was not seen to end, the others' let go by the first release: " + std::to_string(left >> 20) + " MiB left" + shown(u));
        stays = left;
        staysRanges = ranges();
        check(clean(), "R17 and nothing else");
    }
    // R14 (last: no context is used again after it)
    {
        const auto endAfter = (void(*)(long, int))fn(lib, "fake_ended");
        // (beside a buffer that a reset left behind, whose unmapping was refused then)
        out = anew();
        read(cam, out, 2); read(cam, out, 2);
        reset();
        out = output(64*MiB);
        refuse(0, 1);
        setenv("CPPTIFF_GPU_ROOM", "0", 1);
        read(cam, out, 2);
        unsetenv("CPPTIFF_GPU_ROOM");
        refuse(-1, 0);
        const uint64_t left = mapped() - stays;
        read(cam, out, 2); read(cam, out, 2);
        const uint64_t was = mapped();
        maps();
        endAfter(0, 719);
        std::string err;
        gpuReadTiff({GpuTiffRead{cam.path, {}, (void*)(uintptr_t)out}}, false, nullptr, 2, err, nullptr);
        gpuReleaseTiffBuffers();
        gpuReleaseTiffBuffers();
        check(left && was > stays + left && mapped() == was, "R14 the context ended by an error: " + std::to_string(was >> 20) + " MiB mapped before and " + std::to_string(mapped() >> 20) + " after two releases; " + err.substr(0, 120));
    }
    std::printf("%d of %d checks passed\n", total - failures, total);
    return failures != 0;
}
