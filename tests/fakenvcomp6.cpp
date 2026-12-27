// A stand-in for nvCOMP 6's zstd and deflate decompressors, for tests/gpuidle.cpp, gpushort.cpp and gpuheld.cpp: libzstd's and libdeflate's, beside
// tests/fakecuda.cpp. Its temporary memory is 3.05 times the output, as nvCOMP's is for strips of 64 KiB and more.
// Built twice: fakeNvcomp6 has no build id that the library knows, and fakeNvcomp61 that of nvCOMP 6.1.0.15, whose need zstdwork.h counts (tests/gpucount.cpp)
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <zstd.h>
#include <libdeflate.h>
#include <vector>
#include <mutex>
#include <thread>
#include <chrono>
#define ZSTDWORK_NAMESPACE fake_zstdwork
#include "gpu/zstdwork.h"
#define X extern "C" __attribute__((visibility("default")))
struct O { int b, a, c; char r[52]; };
struct Al { size_t i, o, t; };
// (what its first batch in a context takes of the device's memory for good, as nvCOMP's start does; and in which context, counted
// by resets, it did)
extern "C" { int cuMemAlloc_v2(unsigned long long*, size_t); long fake_resets(); int fake_works(); const void* fake_meant(unsigned long long); void fake_behind(); void fake_work_at(unsigned long long, size_t, void*); size_t fake_before(unsigned long long); size_t fake_onward(unsigned long long); size_t fake_ownbehind(unsigned long long, unsigned long long, void*); }
static size_t startBytes = 0;
static long startedIn = -1, deflateIn = -1;
X void fake_start(size_t bytes){ startBytes = bytes; }
X int fake_started(){ return startedIn == fake_resets(); }
// (the first batch in a context takes so long; or fails, as it does where nvCOMP finds its libraries' memory refused)
static int startMs = 0, startNo = 0;
X void fake_startms(int ms){ startMs = ms; }
X void fake_refusestart(int on){ startNo = on; }
static long decodes = 0;
// (batches decoded since last read)
X long fake_decodes(){ const long n = decodes; decodes = 0; return n; }
X int nvcompGetProperties(uint32_t* p){ p[0] = 6100; p[1] = 12090; return 0; }
X int nvcompBatchedZstdDecompressGetRequiredAlignments(O, Al* a){ a->i = a->o = a->t = 1; return 0; }
// (of: 3.05 but where a test wants less named than the strips take)
static double named = 3.05;
X void fake_names(double of){ named = of; }
X int nvcompBatchedZstdDecompressGetTempSize(size_t, size_t, O, size_t* t, size_t total, void*){ *t = (size_t)(named*(double)total); return 0; }
// (for tests/gpuchecks.cpp: a result otherwise than it should be, in one batch, counted from this call on, or in every one (-1))
static struct { long batch = -1, which = -1, from = -1; size_t at = 0, n = 0, size = 0; int status = 0; } result;
static long batches = 0;
// (at counted back from the end of the memory that holds the output, its last multiple of 16 bytes; and how big that memory was in the last batch)
static bool resultBack = false;
static size_t outBuffer = 0;
X void fake_resultback(int on){ resultBack = on != 0; }
X size_t fake_outbuffer(){ return outBuffer; }
X void fake_result(long batch, long which, size_t at, size_t n, size_t size, int status, long from){ result = {batch, which, from, at, n, size, status}; batches = 0; }
// (the least room that a batch had between its last strip and the end of the memory that holds the output, since last asked; ~0: no batch)
static std::atomic<size_t> leastRoom{~(size_t)0};
X size_t fake_leastroom(){ return leastRoom.exchange(~(size_t)0); }
X int cuMemGetAddressRange_v2(unsigned long long*, size_t*, unsigned long long);
// (the least room that a batch of zstd strips had in front of its first strip, since last asked: from the start of the memory that holds the output, or from the
// first of the strips as stored where these lie in front of it in the same memory; ~0: no batch. fake_leastfrontother: a batch of deflate strips)
static std::atomic<size_t> leastFront{~(size_t)0}, leastFrontOther{~(size_t)0};
X size_t fake_leastfront(){ return leastFront.exchange(~(size_t)0); }
X size_t fake_leastfrontother(){ return leastFrontOther.exchange(~(size_t)0); }
// (so many of the next batches refused before any of their work, as where the driver has no memory for the kernels' code)
static std::atomic<int> noMemory{0};
X void fake_nomemory(int n){ noMemory = n; }
// (how many of the n streams of a call are strips: after them come the small frames of the library's own, maybe one alone. Each is known by its bytes, those of fillFrame in
// gpureadtiff.cpp, and by where they lie: all of one input, behind nvCOMP's arrays in the same memory, where every strip as stored lies in front of them. table: the array of
// the inputs' addresses as the call gives it; in: where it is read)
static size_t stripsOf(const void* const* table, const void* const* in, const size_t* nin, const size_t* cap, const size_t n){
    static const unsigned char own[] = {0x28, 0xB5, 0x2F, 0xFD, 0x20, 16, 0x83, 0, 0, 0};
    size_t k = n;
    while(k && cap[k - 1] == 16 && nin[k - 1] == sizeof own && in[k - 1] == in[n - 1] && (const void*)in[k - 1] > (const void*)table &&
          !std::memcmp(fake_meant((unsigned long long)in[k - 1]), own, sizeof own)) k--;
    return k;
}
// (one: decodes a stream into at most cap bytes, and returns whether it did)
template<class F> static int batch(long &in_, const void* const* stored, const size_t* nin, const size_t* cap, size_t* got, size_t n, int* st, void* const* out, F one){
    decodes++;
    if(noMemory > 0 && noMemory-- > 0) return 1000;
    if(in_ != fake_resets()){
        unsigned long long p = 0;
        fake_behind();
        if(startNo) return 1000;
        if(startMs) std::this_thread::sleep_for(std::chrono::milliseconds(startMs));
        if(startBytes && cuMemAlloc_v2(&p, startBytes)) return 1000;
        in_ = fake_resets();
    }
    for(size_t i = 0; i < n; i++){ got[i] = cap[i]; st[i] = !fake_works() || one(i, got[i]) ? 0 : 11; if(st[i]) got[i] = 0; }
    unsigned long long base = 0;
    size_t size = 0;
    const size_t all = n;
    n = stripsOf(stored, stored, nin, cap, n);
    if(n) cuMemGetAddressRange_v2(&base, &size, (unsigned long long)out[0]);
    const long now = batches++;
    if(result.which >= 0 && (size_t)result.which < all && (result.batch < 0 || result.batch == now)){
        const size_t i = (size_t)result.which;
        char* const to = resultBack ? (char*)base + size/16*16 - result.at : (char*)out[i] + cap[i] + result.at;
        if(result.from >= 0 && (size_t)result.from < n) std::memcpy(to, (const char*)out[result.from] + cap[result.from], result.n);
        else for(size_t k = 0; k < result.n; k++) to[k] = (char)(to[k] ^ 0x5A);
        if(result.size) got[i] = result.size;
        if(result.status) st[i] = result.status;
    }
    if(n || !all) outBuffer = size;
    if(size){
        const char *first = (const char*)out[0], *from = (const char*)base, *part = (const char*)stored[0];
        for(size_t i = 0; i < n; i++){ first = std::min(first, (const char*)out[i]); part = std::min(part, (const char*)stored[i]); }
        if(part > from && part <= first) from = part;
        std::atomic<size_t> &least = &in_ == &startedIn ? leastFront : leastFrontOther;
        least = std::min<size_t>(least, (size_t)(first - from));
    }
    char* last = nullptr;
    for(size_t i = 0; i < n; i++) last = std::max(last, (char*)out[i] + cap[i]);
    if(size) leastRoom = std::min<size_t>(leastRoom, (size_t)((char*)base + size - last));
    return 0;
}
// (each batch of zstd strips: how many, the temporary memory given, and what they take of it as zstdwork.h counts it, the strips together. fake_batch: the
// i-th since fake_batchesclear, false after the last. A batch with watch on fills the memory given, as nvCOMP writes in all that its strips take)
struct Batch { size_t n, temp; uint64_t need; size_t total, room, small; };
static std::vector<Batch> given;
// (each zstd strip of them: its place from the start of the memory that holds it, and to that memory's end. fake_place: the i-th, false after the last)
static std::vector<std::pair<size_t, size_t>> places;
static std::vector<unsigned long long> placed;
// (the bytes in front of each and from it on that were there then, and its own)
struct Around { size_t front, on, own; };
static std::vector<Around> around;
static std::mutex givenM;
static bool watch = false;
X void fake_batchesclear(int on){ std::lock_guard<std::mutex> g(givenM); given.clear(); places.clear(); placed.clear(); around.clear(); watch = on != 0; }
X int fake_place(size_t i, size_t* before, size_t* after){ std::lock_guard<std::mutex> g(givenM); if(i >= places.size()) return 0; *before = places[i].first; *after = places[i].second; return 1; }
// (and its address)
X unsigned long long fake_placed(size_t i){ std::lock_guard<std::mutex> g(givenM); return i < placed.size() ? placed[i] : 0; }
X size_t fake_placedaround(size_t i, size_t* front, size_t* own){ std::lock_guard<std::mutex> g(givenM); if(i >= around.size()) return 0; *front = around[i].front; *own = around[i].own; return around[i].on; }
X int fake_batch(size_t i, size_t* n, size_t* temp, uint64_t* need){ std::lock_guard<std::mutex> g(givenM); if(i >= given.size()) return 0; *n = given[i].n; *temp = given[i].temp; *need = given[i].need; return 1; }
// (the small frames of the library's own beside its strips, which n does not count)
X size_t fake_batchsmall(size_t i){ std::lock_guard<std::mutex> g(givenM); return i < given.size() ? given[i].small : 0; }
// (its strips' bytes, and the room between the last of them and the end mark)
X int fake_batchroom(size_t i, size_t* total, size_t* room){ std::lock_guard<std::mutex> g(givenM); if(i >= given.size()) return 0; *total = given[i].total; *room = given[i].room; return 1; }
// (every call for zstd frames from now on, watched or not: how many there were, and how many were given less than all of their frames are counted to take)
static std::atomic<bool> countAll{false};
static std::atomic<long> countedCalls{0}, tooLittle{0};
X void fake_countall(){ countedCalls = tooLittle = 0; countAll = true; }
X long fake_countedcalls(long* few){ *few = tooLittle; return countedCalls; }
X int nvcompBatchedZstdDecompressAsync(const void* const* in, const size_t* nin, const size_t* cap, size_t* got, size_t n, void* temp, size_t tempBytes, void* const* out, O, int* st, void* stream){
    if(countAll){
        fake_zstdwork::Work w;
        for(size_t i = 0; i < n; i++) fake_zstdwork::addFrame(w, (const uint8_t*)in[i], nin[i], cap[i]);
        countedCalls++;
        tooLittle += tempBytes < fake_zstdwork::workBytes(w, 6100, 0);
    }
    fake_work_at((unsigned long long)temp, tempBytes, stream);
    // (in every batch the bytes behind the last strip are the read's own: endGap of them, and the end mark)
    if(n){
        // (a big upload is left out without work, and the tables with it: they are read where they were to come from)
        const auto to = (void* const*)fake_meant((unsigned long long)out);
        const auto sizes = (const size_t*)fake_meant((unsigned long long)cap);
        const size_t k = stripsOf(in, (const void* const*)fake_meant((unsigned long long)in), (const size_t*)fake_meant((unsigned long long)nin), sizes, n);
        unsigned long long last = 0;
        for(size_t i = 0; i < k; i++) last = std::max(last, (unsigned long long)to[i] + sizes[i]);
        const size_t own = k ? fake_ownbehind(last, (unsigned long long)temp, stream) : ~(size_t)0;
        if(own < ((size_t)1 << 20) + 16){ std::printf("FAIL the bytes behind the last strip are the read's own: %zu\n", own); std::fflush(stdout); std::_Exit(86); }
    }
    if(watch){
        fake_zstdwork::Work w;
        for(size_t i = 0; i < n; i++) fake_zstdwork::addFrame(w, (const uint8_t*)in[i], nin[i], cap[i]);
        const size_t all = n, n = stripsOf(in, in, nin, cap, all);
        unsigned long long base = 0;
        size_t size = 0, total = 0;
        char* last = nullptr;
        if(n) cuMemGetAddressRange_v2(&base, &size, (unsigned long long)out[0]);
        for(size_t i = 0; i < n; i++){ last = std::max(last, (char*)out[i] + cap[i]); total += cap[i]; }
        { std::lock_guard<std::mutex> g(givenM); for(size_t i = 0; size && i < n; i++) { const unsigned long long p = (unsigned long long)out[i]; placed.push_back(p); around.push_back({fake_before(p), fake_onward(p), cap[i]}); } for(size_t i = 0; size && i < n; i++) places.push_back({(size_t)((char*)out[i] - (char*)base), (size_t)((char*)base + size - (char*)out[i])}); given.push_back({n, tempBytes, fake_zstdwork::workBytes(w, 6100, 0), total, size ? (size_t)((char*)base + size - last) : 0, all - n}); }
        std::memset(temp, 0xEE, tempBytes);
    }
    return batch(startedIn, in, nin, cap, got, n, st, out, [&](size_t i, size_t &g){ g = ZSTD_decompress(out[i], cap[i], in[i], nin[i]); return !ZSTD_isError(g); });
}
X int nvcompBatchedDeflateDecompressGetRequiredAlignments(O, Al* a){ a->i = a->o = a->t = 1; return 0; }
// (of: the temporary memory of a deflate part, as many bytes as it decodes but where a test wants as little as nvCOMP's own asks for)
static size_t deflateNamed = 0;
X void fake_deflatenames(size_t of){ deflateNamed = of; }
// (FAKE_SIZE_MOST: no size for a deflate part that decodes to more bytes than that)
X int nvcompBatchedDeflateDecompressGetTempSize(size_t, size_t, O, size_t* t, size_t total, void*){
    const char* const most = std::getenv("FAKE_SIZE_MOST");
    if(most && total > std::strtoull(most, nullptr, 10)) return 10;
    if(deflateNamed) total = deflateNamed;
    *t = total;
    return 0;
}
X int nvcompBatchedDeflateDecompressAsync(const void* const* in, const size_t* nin, const size_t* cap, size_t* got, size_t n, void*, size_t, void* const* out, O, int* st, void*){
    libdeflate_decompressor* const d = libdeflate_alloc_decompressor();
    const int r = batch(deflateIn, in, nin, cap, got, n, st, out, [&](size_t i, size_t &g){ return libdeflate_deflate_decompress(d, in[i], nin[i], out[i], cap[i], &g) == LIBDEFLATE_SUCCESS; });
    libdeflate_free_decompressor(d);
    return r;
}
