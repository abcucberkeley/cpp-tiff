// A stand-in for nvCOMP 6's zstd and deflate decompressors, for tests/gpuidle.cpp, gpushort.cpp and gpuheld.cpp: libzstd's and libdeflate's, beside
// tests/fakecuda.cpp. Its temporary memory is 3.05 times the output, as nvCOMP's is for strips of 64 KiB and more
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <zstd.h>
#include <libdeflate.h>
#define X extern "C" __attribute__((visibility("default")))
struct O { int b, a, c; char r[52]; };
struct Al { size_t i, o, t; };
// (what its first batch in a context takes of the device's memory for good, as nvCOMP's start does; and in which context, counted
// by resets, it did)
extern "C" { int cuMemAlloc_v2(unsigned long long*, size_t); long fake_resets(); int fake_works(); void fake_behind(); }
static size_t startBytes = 0;
static long startedIn = -1, deflateIn = -1;
X void fake_start(size_t bytes){ startBytes = bytes; }
X int fake_started(){ return startedIn == fake_resets(); }
static long decodes = 0;
// (batches decoded since last read)
X long fake_decodes(){ const long n = decodes; decodes = 0; return n; }
X int nvcompGetProperties(uint32_t* p){ p[0] = 6100; p[1] = 12090; return 0; }
X int nvcompBatchedZstdDecompressGetRequiredAlignments(O, Al* a){ a->i = a->o = a->t = 1; return 0; }
X int nvcompBatchedZstdDecompressGetTempSize(size_t, size_t, O, size_t* t, size_t total, void*){ *t = (size_t)(3.05*(double)total); return 0; }
// (for tests: a result otherwise than it should be, in one batch, counted from this call on, or in every one (-1))
static struct { long batch = -1, which = -1, from = -1; size_t at = 0, n = 0, size = 0; int status = 0; } result;
static long batches = 0;
X void fake_result(long batch, long which, size_t at, size_t n, size_t size, int status, long from){ result = {batch, which, from, at, n, size, status}; batches = 0; }
// (one: decodes a stream into at most cap bytes, and returns whether it did)
template<class F> static int batch(long &in_, const size_t* cap, size_t* got, size_t n, int* st, void* const* out, F one){
    decodes++;
    if(in_ != fake_resets()){
        unsigned long long p = 0;
        fake_behind();
        if(startBytes && cuMemAlloc_v2(&p, startBytes)) return 1000;
        in_ = fake_resets();
    }
    for(size_t i = 0; i < n; i++){ got[i] = cap[i]; st[i] = !fake_works() || one(i, got[i]) ? 0 : 11; if(st[i]) got[i] = 0; }
    const long now = batches++;
    if(result.which >= 0 && (size_t)result.which < n && (result.batch < 0 || result.batch == now)){
        const size_t i = (size_t)result.which;
        char* const to = (char*)out[i] + cap[i] + result.at;
        if(result.from >= 0 && (size_t)result.from < n) std::memcpy(to, (const char*)out[result.from] + cap[result.from], result.n);
        else for(size_t k = 0; k < result.n; k++) to[k] = (char)(to[k] ^ 0x5A);
        if(result.size) got[i] = result.size;
        if(result.status) st[i] = result.status;
    }
    return 0;
}
X int nvcompBatchedZstdDecompressAsync(const void* const* in, const size_t* nin, const size_t* cap, size_t* got, size_t n, void*, size_t, void* const* out, O, int* st, void*){
    return batch(startedIn, cap, got, n, st, out, [&](size_t i, size_t &g){ g = ZSTD_decompress(out[i], cap[i], in[i], nin[i]); return !ZSTD_isError(g); });
}
X int nvcompBatchedDeflateDecompressGetRequiredAlignments(O, Al* a){ a->i = a->o = a->t = 1; return 0; }
X int nvcompBatchedDeflateDecompressGetTempSize(size_t, size_t, O, size_t* t, size_t total, void*){ *t = total; return 0; }
X int nvcompBatchedDeflateDecompressAsync(const void* const* in, const size_t* nin, const size_t* cap, size_t* got, size_t n, void*, size_t, void* const* out, O, int* st, void*){
    libdeflate_decompressor* const d = libdeflate_alloc_decompressor();
    const int r = batch(deflateIn, cap, got, n, st, out, [&](size_t i, size_t &g){ return libdeflate_deflate_decompress(d, in[i], nin[i], out[i], cap[i], &g) == LIBDEFLATE_SUCCESS; });
    libdeflate_free_decompressor(d);
    return r;
}
