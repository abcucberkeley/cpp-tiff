// The kernels that place a part's strips, compiled for the CPU and run one thread after another: src/gpu/kernels.cu as it is, with the
// words of CUDA C it uses defined here (the kernels whose threads work together are compiled too, but not run).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(n)
#define __shared__ static
struct Dim3 { unsigned x, y, z; };
static Dim3 blockIdx, blockDim, threadIdx, gridDim;
template<class T> static void atomicAdd(T* p, const T v){ *p += v; }
template<class T> static void atomicMin(T* p, const T v){ if(v < *p) *p = v; }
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

int main(){
    long tried = 0;
    const long wrong = placesOnlyGood(tried);
    std::printf("%ld checks, %ld wrong\n", tried, wrong);
    return wrong != 0;
}
