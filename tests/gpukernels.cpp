// The kernels that check nvCOMP's output, compiled for the CPU and run one thread after another: src/gpu/kernels.cu as it is, with the
// words of CUDA C it uses defined here (the kernels whose threads work together are compiled too, but not run).
#include <algorithm>
#include "outputchecks.h"
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(n)
#define __shared__ static
struct Dim3 { unsigned x, y, z; };
static Dim3 blockIdx, blockDim, threadIdx, gridDim;
template<class T> static void atomicAdd(T* p, const T v){ *p += v; }
template<class T> static void atomicMin(T* p, const T v){ if(v < *p) *p = v; }
template<class T> static void atomicOr(T* p, const T v){ *p |= v; }
template<class T> static T __ldg(const T* p){ return *p; }
template<class T> static T min(const T a, const T b){ return std::min(a, b); }
static void __syncthreads(){}
static void __syncwarp(){}
static bool __any_sync(unsigned, const bool b){ return b; }
static unsigned __ballot_sync(unsigned, const bool b){ return b; }
template<class T> static T __shfl_sync(unsigned, const T v, int){ return v; }
template<class T> static T __shfl_up_sync(unsigned, const T v, int){ return v; }
static int __ffs(const int v){ for(int k = 0; k < 32; k++) if(v >> k & 1) return k + 1; return 0; }
static unsigned __byte_perm(const unsigned v, unsigned, unsigned){ return v >> 24 | (v >> 8 & 0xFF00u) | (v << 8 & 0xFF0000u) | v << 24; }
struct uint4 { unsigned x, y, z, w; };
#include "gpu/kernels.cu"

struct Cpu {
    std::vector<uint8_t> memory;
    uint64_t base = 0;
    bool room(const uint64_t bytes){ memory.assign(bytes + 16, 0); base = ((uint64_t)(uintptr_t)memory.data() + 15)/16*16; return true; }
    void put(const uint64_t at, const void* from, const size_t n){ std::memcpy((void*)(uintptr_t)(base + at), from, n); }
    void get(void* to, const uint64_t at, const size_t n){ std::memcpy(to, (const void*)(uintptr_t)(base + at), n); }
    template<class F> void run(const uint32_t n, const F f){
        gridDim = {outputCheckBlocks(n), 1, 1};
        blockDim = {256, 1, 1};
        for(unsigned b = 0; b < gridDim.x; b++) for(unsigned t = 0; t < 256; t++){ blockIdx = {b, 0, 0}; threadIdx = {t, 0, 0}; f(); }
    }
    void mark(const OutputCheck &c){ run(c.marked, [&]{ ct_mark((const u64*)c.outPtr, (const u64*)c.outBytes, c.marked, c.endMark, c.keyA, c.keyB); }); }
    void check(const OutputCheck &c){
        run(c.all, [&]{ ct_check((const int*)c.status, (const u64*)c.got, (const u64*)c.outBytes, c.all, (u32*)c.bad, (u32*)c.first, (const u64*)c.outPtr, c.marked, c.endMark, c.keyA, c.keyB, (const u64*)c.least); });
    }
};

// Nothing of a part whose check failed is placed or changed (bad: what ct_check counted, 0 for a part with nothing to check)
static long placesOnlyGood(long &tried){
    const u32 rows = 5, cols = 7;
    std::vector<u16> in(rows*cols), out;
    for(u32 i = 0; i < in.size(); i++) in[i] = (u16)(i*31 + 1);
    Unit u{};
    u.rows = u.y = rows;
    u.cols = u.x = u.pitch = cols;
    u.samples = 1;
    u.plane = 0xFFFF;
    u.es = 2;
    u.predictor = 1;
    const u32 bad[2] = {0, 0x80000001u}, list = 0;
    long wrong = 0;
    const auto run = [&](const unsigned threads, const auto f){
        gridDim = {1, 1, 1};
        blockDim = {threads, 1, 1};
        blockIdx = {0, 0, 0};
        for(unsigned t = 0; t < threads; t++){ threadIdx = {t, 0, 0}; f(); }
    };
    for(const u32* b : {(const u32*)nullptr, bad, bad + 1}){
        const bool placed = b != bad + 1;
        out.assign(in.size(), 0x3333);
        u.out = (u64)(uintptr_t)out.data();
        u.predictor = 1;
        run(256, [&]{ ct_place_c16(&u, 1, (u8*)in.data(), nullptr, b); });
        wrong += (out == in) != placed;
        if(!placed){
            run(32, [&]{ ct_place_f16(&u, 1, (u8*)in.data(), nullptr, b); });
            wrong += out != std::vector<u16>(in.size(), 0x3333);
            tried++;
        }
        std::vector<u16> v = in;
        u.predictor = 2;
        run(128, [&]{ ct_unpredict(&u, &list, 1, (u8*)v.data(), nullptr, b); });
        std::vector<u16> sums = in;
        for(u32 r = 0; r < rows; r++) for(u32 c = 1; c < cols; c++) sums[r*cols + c] = (u16)(sums[r*cols + c] + sums[r*cols + c - 1]);
        wrong += v != (placed ? sums : in);
        tried += 2;
    }
    return wrong;
}

// Sizes that nvCOMP reports up to the end mark and into it, of 5 strips of 1000 bytes, 1024 apart, the mark at 8192: one that reaches into the mark
// counts as a changed end mark, however many do, and none where nvCOMP left no report
static long toldSizes(Cpu &m, long &tried){
    struct Case { u64 told[5]; long change; u32 bad, first; int status = 0; };
    const u64 k = 1000, far = ~0ull;
    const u32 none = ~0u, mark = 0x80000000u;
    long wrong = 0;
    for(const Case &c : std::vector<Case>{{{k, k, k, k, k}, -1, 0, none}, {{k, k, 1001, k, k}, -1, 1, 2}, {{8192, k, k, k, k}, -1, 1, 0}, {{8193, k, k, k, k}, -1, mark | 1, 0}, {{k, k, k, 8192 - 3072, k}, -1, 1, 3},
                                          {{k, k, k, 8193 - 3072, k}, -1, mark | 1, 3}, {{k, far, k, far - 7, k}, -1, mark | 2, 1}, {{k, k, k, k, k}, 8192, mark, none}, {{k, k, k, k, far}, 8207, mark | 1, 4}, {{k, k, k, k, k}, 1000, 1, 0}, {{k, k, k, k, k}, 8191, 0, none}, {{far, far, far, far, far}, -1, 5, 0, -1}}){
        m.room(8192 + 16);
        u64 out[5], want[5];
        const int status[5] = {c.status, c.status, c.status, c.status, c.status};
        for(u64 i = 0; i < 5; i++){ out[i] = m.base + 1024*i; want[i] = k; }
        u32 bad = 0, first = none;
        m.run(5, [&]{ ct_mark(out, want, 5, m.base + 8192, 0x1234, 0x9876); });
        if(c.change >= 0) *(uint8_t*)(uintptr_t)(m.base + (u64)c.change) ^= 1;
        m.run(5, [&]{ ct_check(status, c.told, want, 5, &bad, &first, out, 5, m.base + 8192, 0x1234, 0x9876, want); });
        wrong += bad != c.bad || first != c.first;
        tried++;
    }
    return wrong;
}

int main(){
    Cpu m;
    long tried = 0, wrong = 0;
    for(const uint32_t n : {1u, 2u, 255u, 256u, 257u, 3000u, 300000u}) for(const uint32_t lzw : {0u, 5u}) wrong += outputChecks(m, n, lzw, tried);
    wrong += placesOnlyGood(tried);
    wrong += toldSizes(m, tried);
    std::printf("%ld checks, %ld wrong\n", tried, wrong);
    return wrong != 0;
}
