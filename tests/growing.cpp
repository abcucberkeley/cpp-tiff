// A stack that another program makes longer while its slices are counted: each slice's pixels and directory are written behind the
// file's end, then the link to it (libtiff writes the link first), so the file is whole at every moment. getTiffInfo and
// getImageSizeZ must give a number of slices that it had during the call, never an error: a handle with a memory map sees the file
// as long as it was when it was opened, so a link written since led out of the map and passed for that of a file cut short.
// Windows and macOS map the files they count. Linux does not: there this is built once more with the map (growing_map in
// CMakeLists.txt). Usage: growingTest <folder>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>
#include "helperfunctions.h"
#ifdef CPPTIFF_TEST_WITH_MAP
#include "tiffio.h"
#include "stripdecode.h"
// (of the readers, which this build leaves out; asked only for ImageJ's stacks)
bool imageJStored(TIFF*, const char*){ return true; }
#endif

using Clock = std::chrono::steady_clock;
static const uint32_t pixels = 32, directory = 2 + 9*12 + 4, bytes = pixels + directory;

static void put(uint8_t* b, uint32_t v, int n){ for(int i = 0; i < n; i++) b[i] = (uint8_t)(v >> 8*i); }

// Slice z of 4 x 4 pixels of 16 bits and its directory, whose link is 0
static void slice(uint8_t* b, uint32_t z){
    const uint32_t at = 8 + z*bytes, tag[9][3] = {{256, 4, 4}, {257, 4, 4}, {258, 3, 16}, {259, 3, 1}, {262, 3, 1}, {273, 4, at}, {277, 3, 1}, {278, 4, 4}, {279, 4, pixels}};
    std::fill(b, b + pixels, (uint8_t)7);
    uint8_t* d = b + pixels;
    put(d, 9, 2);
    for(int i = 0; i < 9; i++){
        put(d + 2 + 12*i, tag[i][0], 2);
        put(d + 4 + 12*i, tag[i][1], 2);
        put(d + 6 + 12*i, 1, 4);
        put(d + 10 + 12*i, tag[i][2], 4);
    }
    put(d + directory - 4, 0, 4);
}

int main(int argc, char** argv){
    const std::string path = std::string(argc > 1 ? argv[1] : ".") +
#ifdef CPPTIFF_TEST_WITH_MAP
        "/growing_map.tif";
#else
        "/growing.tif";
#endif
    int failures = 0;
    // (slices at the start, microseconds from one to the next, slices added)
    const struct { uint32_t first, pace, more; } ways[] = {{1, 20, 20000}, {5000, 100, 10000}, {5000, 1000, 2000}, {2, 10000, 150}};
    for(const auto &way : ways){
        std::vector<uint8_t> b(8 + (size_t)way.first*bytes);
        b[0] = b[1] = 'I';
        put(&b[2], 42, 2);
        put(&b[4], 8 + pixels, 4);
        for(uint32_t z = 0; z < way.first; z++){
            slice(&b[8 + (size_t)z*bytes], z);
            if(z) put(&b[8 + (size_t)z*bytes - 4], 8 + z*bytes + pixels, 4);
        }
        FILE* f = std::fopen(path.c_str(), "wb+");
        if(!f || std::setvbuf(f, NULL, _IONBF, 0) || std::fwrite(b.data(), 1, b.size(), f) != b.size()){ std::printf("FAIL  cannot write %s\n", path.c_str()); return 1; }
        std::atomic<uint32_t> now{way.first};   // (the slices the file has)
        std::atomic<bool> done{false}, stop{false}, unwritten{false};
        std::thread writer([&]{
            auto next = Clock::now();
            uint8_t s[bytes], link[4];
            for(uint32_t z = way.first; z < way.first + way.more && !stop; z++){
                for(next = std::max(next + std::chrono::microseconds(way.pace), Clock::now()); Clock::now() < next;){
                    if(way.pace >= 1000) std::this_thread::sleep_until(next); else std::this_thread::yield();
                }
                slice(s, z);
                put(link, 8 + z*bytes + pixels, 4);
                if(std::fseek(f, (long)(8 + z*bytes), SEEK_SET) || std::fwrite(s, 1, bytes, f) != bytes
                   || std::fseek(f, (long)(8 + z*bytes - 4), SEEK_SET) || std::fwrite(link, 1, 4, f) != 4){ unwritten = true; break; }
                now = z + 1;
            }
            done = true;
        });
        long calls = 0, errors = 0, wrong = 0;
        std::string first;
        const auto start = Clock::now();
        while(!done && Clock::now() - start < std::chrono::seconds(20)) for(const bool info : {true, false}){
            const uint32_t before = now;
            uint64_t z = 0;
            if(info){
                TiffInfo i;
                const uint8_t bad = getTiffInfo(path.c_str(), i);
                z = bad ? 0 : i.z;
            }
            else z = getImageSizeZ(path.c_str());   // (prints why it fails)
            const uint32_t after = now;
            calls++;
            // (one more: linked, but not counted yet)
            const bool outside = z && (z < before || z > (uint64_t)after + 1);
            if(!z) errors++;
            if(outside) wrong++;
            if((!z || outside) && first.empty())
                first = std::string(" (first: ") + (info ? "getTiffInfo " : "getImageSizeZ ") + (z ? std::to_string(z) + " slices" : "an error") + ", " + std::to_string(before) + " to " + std::to_string(after) + " there)";
            if(errors + wrong >= 100) stop = true;
        }
        stop = true;
        writer.join();
        std::fclose(f);
        const uint32_t end = now;
        const bool ok = !errors && !wrong && !unwritten && calls && getImageSizeZ(path.c_str()) == end;
        if(!ok) failures++;
        std::printf("%s  growing  from %u slices, one more every %u us: %ld calls, %ld errors, %ld wrong numbers%s%s\n", ok ? "PASS" : "FAIL", way.first, way.pace, calls, errors, wrong,
                    first.c_str(), unwritten ? "; the file could not be written" : "");
        std::fflush(stdout);
        std::remove(path.c_str());
    }
    return failures ? 1 : 0;
}
