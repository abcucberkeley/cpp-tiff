// A library that calls itself nvCOMP 4.0.0 (its nvcompGetProperties, nothing else), for tests/nvcompload.cpp: cpp-tiff
// must refuse it, close it and try the next candidate
#include <cstdint>
extern "C" __attribute__((visibility("default"))) int nvcompGetProperties(uint32_t* p){
    p[0] = 4000;    // (4.0.0)
    p[1] = 12000;
    return 0;
}
