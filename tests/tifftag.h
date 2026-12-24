// For the tests that damage a file on purpose: one tag of one directory of a little-endian classic TIFF or BigTIFF, changed in
// place. Its number becomes to; with a type also its value (one SHORT, 3, or LONG, 4); with an element k >= 0 only element k of
// its values. False if the file has no such tag. (The numbers of a directory's tags should still go up.)
#ifndef CPPTIFF_TESTS_TIFFTAG_H
#define CPPTIFF_TESTS_TIFFTAG_H
#include <cstdint>
#include <cstdio>
#include <string>
static bool patchTag(const std::string& path, const uint64_t page, const uint16_t tag, const uint16_t to, const int type = 0,
                     const uint64_t value = 0, const int64_t k = -1){
    FILE* f = std::fopen(path.c_str(), "r+b");
    if(!f) return false;
    bool ok = true;
    auto get = [&](const uint64_t pos, const int n){
        uint8_t b[8] = {};
        ok = ok && !std::fseek(f, (long)pos, SEEK_SET) && std::fread(b, 1, n, f) == (size_t)n;
        uint64_t v = 0;
        for(int i = n; i-- > 0;) v = v << 8 | b[i];
        return v;
    };
    auto put = [&](const uint64_t pos, const int n, const uint64_t v){
        uint8_t b[8];
        for(int i = 0; i < n; i++) b[i] = (uint8_t)(v >> 8*i);
        ok = ok && !std::fseek(f, (long)pos, SEEK_SET) && std::fwrite(b, 1, n, f) == (size_t)n;
    };
    const bool big = get(2, 2) == 43;
    const int num = big ? 8 : 2, entry = big ? 20 : 12, off = big ? 8 : 4;
    uint64_t dir = get(big ? 8 : 4, off);
    for(uint64_t p = 0; ok && p < page; p++) dir = get(dir + num + get(dir, num)*entry, off);
    const uint64_t n = ok ? get(dir, num) : 0;
    bool found = false;
    for(uint64_t e = 0; ok && !found && e < n; e++){
        const uint64_t at = dir + num + e*entry, field = at + 4 + off;
        if(get(at, 2) != tag) continue;
        found = true;
        put(at, 2, to);
        if(k >= 0){
            const uint64_t t = get(at + 2, 2), count = get(at + 4, off);
            const int size = t == 16 ? 8 : t == 4 ? 4 : 2;
            if((uint64_t)k >= count) ok = false;
            else put((count*size <= (uint64_t)off ? field : get(field, off)) + k*size, size, value);
        }
        else if(type){
            put(at + 2, 2, (uint64_t)type);
            put(at + 4, off, 1);
            put(field, off, value);
        }
    }
    return std::fclose(f) == 0 && ok && found;
}
#endif
