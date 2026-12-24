// The check of nvCOMP's output (src/gpu/kernels.cu's ct_mark and ct_check) against results changed one at a time: the kernels compiled
// for the CPU in tests/gpukernels.cpp, and the library's own PTX on a GPU in tests/gputest.cpp.
#ifndef CPPTIFF_TESTS_OUTPUTCHECKS_H
#define CPPTIFF_TESTS_OUTPUTCHECKS_H
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// What the kernels are given, addresses of the machine that runs them
struct OutputCheck { uint64_t outPtr, outBytes, status, got, bad, first, endMark, keyA, keyB, least; uint32_t marked, all; };
// (as readBody launches them: blocks of 256 threads, at most 1,024)
inline unsigned outputCheckBlocks(const uint32_t n){ return std::min<uint32_t>(1024, (n + 255)/256); }

// m: put(at, data, n) and get(data, at, n) copy to and from its `bytes` bytes, base their address, mark(c) and check(c) run the
// kernels. Returns the wrong answers, and counts all in tried
template<class Machine> long outputChecks(Machine &m, const uint32_t n, const uint32_t lzw, long &tried){
    const uint32_t all = n + lzw;               // (LZW strips come last and are not marked)
    std::vector<uint64_t> size(all), ptr(all), off(all), least(all);     // (size: the room; least: fewer bytes for some, as a short last strip's)
    std::vector<int32_t> status(all, 0);
    uint64_t at = 0;
    for(uint32_t i = 0; i < all; i++){
        size[i] = 1 + (i*7919ull) % (n > 1000 ? 90 : 3000);
        least[i] = i < n && (i % 3 == 1 || n < 3) ? (size[i] + 2)/3 : size[i];
        off[i] = at;
        at = (at + size[i] + (i < n ? 16 : 0) + 15)/16*16;
    }
    const uint64_t end = at + 4096, tables = end + 64, statuses = tables + 32ull*all, found = (statuses + 4ull*all + 15)/16*16, bytes = found + 8;
    if(!m.room(bytes)) return 1;
    std::vector<uint8_t> was(end + 16);
    for(size_t i = 0; i < was.size(); i++) was[i] = (uint8_t)(i*2654435761u >> 24);
    for(uint32_t i = 0; i < all; i++) ptr[i] = m.base + off[i];
    m.put(0, was.data(), was.size());
    m.put(tables, ptr.data(), 8ull*all);
    m.put(tables + 8ull*all, size.data(), 8ull*all);
    m.put(tables + 16ull*all, size.data(), 8ull*all);
    m.put(tables + 24ull*all, least.data(), 8ull*all);
    m.put(statuses, status.data(), 4ull*all);
    const OutputCheck c{m.base + tables, m.base + tables + 8ull*all, m.base + statuses, m.base + tables + 16ull*all, m.base + found, m.base + found + 4, m.base + end,
                        0x123456789abcdef1ull*(n + 1), 0xfedcba9876543217ull*(n + 3), m.base + tables + 24ull*all, n, all};
    long wrong = 0;
    const auto expect = [&](const uint32_t bad, const uint32_t first, const char* what, const uint32_t i, const int k){
        uint32_t f[2] = {0, 0xFFFFFFFFu};
        m.put(found, f, 8);
        m.check(c);
        m.get(f, found, 8);
        tried++;
        if(f[0] == bad && f[1] == first) return;
        if(++wrong <= 10) std::printf("  %u strips, %s, strip %u, byte %d: %u %u, not %u %u\n", all, what, i, k, f[0], f[1], bad, first);
    };
    m.mark(c);
    // (nothing written but the marks, each of them)
    std::vector<uint8_t> now(was.size()), marks(was.size(), 0);
    m.get(now.data(), 0, now.size());
    for(uint32_t i = 0; i < n; i++) std::memset(&marks[off[i] + size[i]], 1, 16);
    std::memset(&marks[end], 1, 16);
    size_t same = 0, marked = 0, others = 0;
    for(size_t i = 0; i < now.size(); i++){ others += !marks[i] && now[i] != was[i]; marked += marks[i]; same += marks[i] && now[i] == was[i]; }
    tried++;
    if(others || same > marked/8 + 8){ wrong++; std::printf("  %u strips: %zu other bytes written, %zu of %zu not\n", all, others, same, marked); }
    const uint32_t none = 0xFFFFFFFFu;
    expect(0, none, "sound", 0, 0);
    const auto changed = [&](const uint64_t b, const uint32_t bad, const uint32_t first, const char* what, const uint32_t i, const int k){
        const uint8_t v = now[b] ^ (uint8_t)(1u << (k % 8));
        m.put(b, &v, 1);
        expect(bad, first, what, i, k);
        m.put(b, &now[b], 1);
    };
    std::vector<uint32_t> some;
    for(const uint32_t i : {0u, 1u, 254u, 255u, 256u, n/2, n - 1}) if(i < n) some.push_back(i);
    for(const uint32_t i : some) for(int k = 0; k < 16; k++) changed(off[i] + size[i] + k, 1, i, "after it", i, k);
    for(int k = 0; k < 16; k++) changed(end + k, 0x80000000u, none, "end", 0, k);
    // (within a strip, and after an LZW strip, there is nothing to see)
    for(const uint32_t i : some) changed(off[i] + size[i] - 1, 0, none, "within it", i, 0);
    if(lzw && (size[all - 1] & 15)) changed(off[all - 1] + size[all - 1], 0, none, "after an LZW strip", all - 1, 0);
    // (another strip's mark in its place)
    if(n > 1){
        m.put(off[1] + size[1], &now[off[0] + size[0]], 16);
        expect(1, 1, "another's", 1, 0);
        m.put(off[1] + size[1], &now[off[1] + size[1]], 16);
    }
    if(lzw) some.push_back(all - 1);
    for(const uint32_t i : some){
        const int32_t s = 3, ok = 0;
        const uint64_t g = size[i] + 1;
        m.put(statuses + 4ull*i, &s, 4);
        expect(1, i, "status", i, 0);
        m.put(statuses + 4ull*i, &ok, 4);
        m.put(tables + 16ull*all + 8ull*i, &g, 8);
        expect(1, i, "size", i, 0);
        // (from least to the room is right, a byte less is not)
        const uint64_t in[2] = {least[i], (least[i] + size[i])/2}, under = least[i] - 1;
        for(const uint64_t &v : in){ m.put(tables + 16ull*all + 8ull*i, &v, 8); expect(0, none, "a size in between", i, 0); }
        m.put(tables + 16ull*all + 8ull*i, &under, 8);
        expect(1, i, "a size under the least", i, 0);
        m.put(tables + 16ull*all + 8ull*i, &size[i], 8);
    }
    expect(0, none, "sound again", 0, 0);
    return wrong;
}
#endif
