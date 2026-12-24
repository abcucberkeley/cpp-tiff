// What GPU reads say once a CUDA error has ended the context, without a GPU: tests/fakecuda.cpp stands in for the driver and
// tests/fakenvcomp6.cpp for nvCOMP. A program that catches a read's error and reads again gets a GPU error each time that says to start
// a new process; only the read whose own work was queued says that its work may still run. Usage: gpuEndedTest <folder>; needs the
// environment that CMakeLists.txt gives its test.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <dlfcn.h>
#include "gpureadtiff.h"
#include "gpu/gpucommon.h"
#include "tiffio.h"

static const uint64_t X = 256, Y = 256, Z = 4;
static int total = 0, failures = 0;
// (err: the error, shown behind what; by reference, since the read that sets it is made in ok)
static void check(const bool ok, const std::string &what, const std::string &err){
    total++;
    failures += !ok;
    std::printf("%s %s%s\n", ok ? "ok  " : "FAIL", what.c_str(), err.c_str());
    std::fflush(stdout);
}
static uint16_t value(const uint64_t i){ return (uint16_t)(i/9 % 700 + i*i % 11); }
static int count(const std::string &t, const std::string &w){
    int n = 0;
    for(size_t at = 0; (at = t.find(w, at)) != std::string::npos; at += w.size()) n++;
    return n;
}

int main(int argc, char** argv){
    if(argc < 2) return 2;
    const std::string path = std::string(argv[1])+"/ended.tif", gone = "nothing in this process can use the GPU any more", mayRun = "its work may still write into out";
    TIFF* tif = TIFFOpen(path.c_str(), "w");
    if(!tif) return 2;
    std::vector<uint16_t> v(X*Y);
    for(uint64_t z = 0; z < Z; z++){
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)X);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)Y);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)16);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, (uint32_t)Y);
        for(uint64_t i = 0; i < v.size(); i++) v[i] = value(z*v.size() + i);
        if(TIFFWriteEncodedStrip(tif, 0, v.data(), (tmsize_t)(v.size()*2)) < 0 || !TIFFWriteDirectory(tif)) return 2;
    }
    TIFFClose(tif);
    void* const cu = dlopen("libcuda.so.1", RTLD_NOW);
    const auto end = cu ? (void (*)(long, int))dlsym(cu, "fake_ended") : nullptr;
    const auto alloc = cu ? (int (*)(unsigned long long*, size_t))dlsym(cu, "cuMemAlloc_v2") : nullptr;
    std::string why;
    if(!end || !alloc || !gpuReadTiffAvailable(why)){ std::printf("FAIL no stand-ins %s\n", why.c_str()); return 1; }
    unsigned long long out = 0;
    const size_t bytes = X*Y*Z*2;
    if(alloc(&out, bytes)) return 2;
    auto read = [&](std::string &err){
        std::memset((void*)out, 0x33, bytes);
        std::vector<GpuTiffRead> reads{GpuTiffRead{path, {}, (void*)out}};
        err.clear();
        bool ok = !gpuReadTiff(reads, false, nullptr, 2, err, nullptr);
        for(uint64_t k = 0; ok && k < bytes/2; k++) ok = ((const uint16_t*)out)[k] == value(k);
        return ok;
    };
    std::string err;
    check(read(err), "a sound read ", err);
    for(const int code : {700, 719}){
        const std::string how = "error "+std::to_string(code)+" ";
        // (with the read's own work queued: its first launch, or its second)
        for(const long at : {1, 2}){
            end(at, code);
            check(!read(err) && ctcuda::isGpuText(err) && count(err, gone) == 1 && count(err, mayRun) == 1 && err.find("this read ended with a CUDA error (a stand-in's error) after which "+gone) != std::string::npos,
                  how+"at launch "+std::to_string(at)+": ", err);
            for(int again = 0; again < 2; again++) check(!read(err) && ctcuda::isGpuText(err) && count(err, gone) == 1 && !count(err, mayRun), how+"a later read: ", err);
            end(0, 0);
            check(read(err), how+"the stand-in as before: ", err);
        }
        // (by other work of the program, before the read queued anything)
        end(0, code);
        check(!read(err) && ctcuda::isGpuText(err) && count(err, gone) == 1 && !count(err, mayRun), how+"before a read: ", err);
        end(0, 0);
        check(read(err), how+"the stand-in as before: ", err);
    }
    // (an error that ends nothing)
    end(0, 999);
    check(!read(err) && ctcuda::isGpuText(err) && !count(err, gone), "another error: ", err);
    end(0, 0);
    std::printf("%d checks, %d failures\n", total, failures);
    return failures ? 1 : 0;
}
