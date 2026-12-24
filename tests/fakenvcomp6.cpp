// A stand-in for nvCOMP 6's zstd and deflate decompressors, for tests/gpuidle.cpp, gpushort.cpp and gpuheld.cpp: libzstd's and libdeflate's, beside
// tests/fakecuda.cpp. Its temporary memory is 3.05 times the output, as nvCOMP's is for strips of 64 KiB and more
#include <cstdint>
#include <cstddef>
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
// (one: decodes a stream into at most cap bytes, and returns whether it did)
template<class F> static int batch(long &in_, const size_t* cap, size_t* got, size_t n, int* st, F one){
    decodes++;
    if(in_ != fake_resets()){
        unsigned long long p = 0;
        fake_behind();
        if(startBytes && cuMemAlloc_v2(&p, startBytes)) return 1000;
        in_ = fake_resets();
    }
    for(size_t i = 0; i < n; i++){ got[i] = cap[i]; st[i] = !fake_works() || one(i, got[i]) ? 0 : 11; if(st[i]) got[i] = 0; }
    return 0;
}
X int nvcompBatchedZstdDecompressAsync(const void* const* in, const size_t* nin, const size_t* cap, size_t* got, size_t n, void*, size_t, void* const* out, O, int* st, void*){
    return batch(startedIn, cap, got, n, st, [&](size_t i, size_t &g){ g = ZSTD_decompress(out[i], cap[i], in[i], nin[i]); return !ZSTD_isError(g); });
}
X int nvcompBatchedDeflateDecompressGetRequiredAlignments(O, Al* a){ a->i = a->o = a->t = 1; return 0; }
X int nvcompBatchedDeflateDecompressGetTempSize(size_t, size_t, O, size_t* t, size_t total, void*){ *t = total; return 0; }
X int nvcompBatchedDeflateDecompressAsync(const void* const* in, const size_t* nin, const size_t* cap, size_t* got, size_t n, void*, size_t, void* const* out, O, int* st, void*){
    libdeflate_decompressor* const d = libdeflate_alloc_decompressor();
    const int r = batch(deflateIn, cap, got, n, st, [&](size_t i, size_t &g){ return libdeflate_deflate_decompress(d, in[i], nin[i], out[i], cap[i], &g) == LIBDEFLATE_SUCCESS; });
    libdeflate_free_decompressor(d);
    return r;
}
