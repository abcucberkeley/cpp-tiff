// For the tests of reads that are told that they are short of GPU memory (GpuTiffScratch::askShort, its point 13), which the library as it
// is shipped tells none: CPPTIFF_GPU_TEST_FAIL is set only by hooks(), which always adds borrow:3, and the reads are counted that were
// told (askedRead), so that a test can say at its end that some were: with the question off, most of them would pass with nothing asked
#ifndef CPPTIFF_TESTS_OLDQUESTION_H
#define CPPTIFF_TESTS_OLDQUESTION_H
#include <atomic>
#include <cstdlib>
#include <string>
#include <vector>
#include "gpureadtiff.h"
static std::atomic<long> toldShort{0};
static void hooks(const std::string &h){ setenv("CPPTIFF_GPU_TEST_FAIL", (h + (h.empty() ? "" : ",") + "borrow:3").c_str(), 1); }
static uint8_t askedRead(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threads, std::string &err, GpuTiffScratch* s = nullptr, const std::vector<uint64_t>* outBytes = nullptr){
    const uint8_t r = gpuReadTiff(reads, flipXY, stream, threads, err, s, outBytes);
    toldShort += s && s->isShort;
    return r;
}
#endif
