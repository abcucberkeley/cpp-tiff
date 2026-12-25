// nvCOMP's output is checked before it is used, without a GPU: tests/fakecuda.cpp stands in for the driver and tests/fakenvcomp6.cpp
// for nvCOMP. Usage: gpuChecksTest <folder>; needs the environment that CMakeLists.txt gives its test.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "gpu/gpucommon.h"
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "tiffio.h"

// (a file: its stand-in values' number, its size and rows per strip, and whether a slice's short last strip is stored with all its rows)
struct File { std::string path; uint64_t id; int compression; uint64_t x = 512, y = 256, z = 8, rows = 64; bool whole = false; };     // (strips of 64 KiB, four a slice, 2 MiB a file)
static int total = 0, failures = 0;
// (err: the error, shown behind what; by reference, since the read that sets it is made in ok)
static void check(const bool ok, const std::string &what, const std::string &err = {}){
    total++;
    failures += !ok;
    std::printf("%s %s%s\n", ok ? "ok  " : "FAIL", what.c_str(), err.c_str());
    std::fflush(stdout);
}

static uint16_t value(const uint64_t file, const uint64_t i){ return (uint16_t)(file*1000 + i/9 % 700 + i*i % 11); }

// damaged: a byte near the end of a strip of the last slice but one changed, the first from there on that the CPU's reader then refuses
static bool writeFile(const File &w, const bool damaged = false){
    const char* const path = w.path.c_str();
    TIFF* tif = TIFFOpen(path, "w");
    bool ok = tif != nullptr;
    std::vector<uint16_t> v(w.x*w.y), last(w.x*w.rows, 0x5555);
    for(uint64_t z = 0; ok && z < w.z; z++){
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)w.x);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)w.y);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)16);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, w.compression);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, (uint32_t)w.rows);
        for(uint64_t i = 0; i < v.size(); i++) v[i] = value(w.id, z*v.size() + i);
        for(uint64_t s = 0; ok && s*w.rows < w.y; s++){
            const uint64_t rows = std::min(w.rows, w.y - s*w.rows);
            uint16_t* from = v.data() + s*w.rows*w.x;
            if(w.whole && rows < w.rows){ std::copy(from, from + rows*w.x, last.begin()); from = last.data(); }
            ok = TIFFWriteEncodedStrip(tif, (uint32_t)s, from, (tmsize_t)((w.whole ? w.rows : rows)*w.x*2)) > 0;
        }
        ok = ok && TIFFWriteDirectory(tif);
    }
    if(tif) TIFFClose(tif);
    if(!ok || !damaged) return ok;
    tif = TIFFOpen(path, "r");
    if(!tif || !TIFFSetDirectory(tif, (tdir_t)(w.z - 2))) return false;
    const long end = (long)(TIFFGetStrileOffset(tif, 1) + TIFFGetStrileByteCount(tif, 1));
    TIFFClose(tif);
    std::vector<uint16_t> all(w.x*w.y*w.z);
    auto change = [&](const long at){
        FILE* f = std::fopen(path, "r+b");
        if(!f) return;
        std::fseek(f, at, SEEK_SET);
        const int c = std::fgetc(f);
        std::fseek(f, at, SEEK_SET);
        std::fputc(c ^ 0xA5, f);
        std::fclose(f);
    };
    for(long at = end - 12; at > end - 60; at--){
        change(at);
        TiffInfo info;
        if(getTiffInfo(path, info)) return false;
        if(!readTiffParallelInfo(path, info, all.data(), 0, {})) return true;
        change(at);
    }
    return false;
}

int main(int argc, char** argv){
    if(argc < 2) return 2;
    const std::string dir = argv[1];
    void* const nv = dlopen(std::getenv("CPPTIFF_NVCOMP_LIBRARY"), RTLD_NOW);
    void* const cu = dlopen("libcuda.so.1", RTLD_NOW);
    if(!nv || !cu){ std::printf("FAIL no stand-ins\n"); return 1; }
    const auto result = (void (*)(long, long, size_t, size_t, size_t, int, long))dlsym(nv, "fake_result");
    const auto decodes = (long (*)())dlsym(nv, "fake_decodes"), strays = (long (*)())dlsym(cu, "fake_strays"), keysAgain = (long (*)())dlsym(cu, "fake_keysagain");
    const auto alloc = (int (*)(unsigned long long*, size_t))dlsym(cu, "cuMemAlloc_v2");
    const auto back = (void (*)(int))dlsym(nv, "fake_resultback");
    const auto outBuffer = (size_t (*)())dlsym(nv, "fake_outbuffer"), leastRoom = (size_t (*)())dlsym(nv, "fake_leastroom");
    const auto setFree = (void (*)(uint64_t))dlsym(cu, "fake_free");
    const auto refuse = (void (*)(long, long))dlsym(cu, "fake_refuse");
    const auto freeMem = (int (*)(unsigned long long))dlsym(cu, "cuMemFree_v2");
    std::string why;
    if(!result || !decodes || !strays || !keysAgain || !alloc || !freeMem || !refuse || !back || !outBuffer || !leastRoom || !setFree || !gpuReadTiffAvailable(why)){ std::printf("FAIL no stand-ins %s\n", why.c_str()); return 1; }
    const std::string onCpu = "would have been read on the CPU";
    const auto has = [](const std::string &s, const std::string &part){ return s.find(part) != std::string::npos; };
    long outside = 0;
    setFree((uint64_t)6 << 30);
    for(const bool lend : {false, true}) for(const char* part : {"64", "1"}){
        setenv("CPPTIFF_GPU_PART_MAX_MB", part, 1);
        const std::string where = std::string(lend ? ", borrowed" : "")+", parts of "+part+" MiB: ";
        const bool small = std::atoi(part) == 1;
        // (reads files at once into memory of 0x33; whether all are right, the error, and the profile's line)
        std::string err, line;
        auto read = [&](const std::vector<File> &files, const bool noCpu){
            std::vector<unsigned long long> out(files.size());
            std::vector<GpuTiffRead> reads;
            for(size_t i = 0; i < files.size(); i++){
                const size_t bytes = files[i].x*files[i].y*files[i].z*2;
                if(alloc(&out[i], bytes)) return false;
                std::memset((void*)out[i], 0x33, bytes);
                reads.push_back(GpuTiffRead{files[i].path, {}, (void*)out[i]});
            }
            unsigned long long block = 0;
            GpuTiffScratch scratch;
            if(lend){
                scratch.bytes = (uint64_t)64 << 20;
                if(alloc(&block, scratch.bytes)) return false;
                scratch.base = (void*)block;
            }
            setenv("CPPTIFF_GPU_TEST_NO_CPU", noCpu ? "1" : "0", 1);
            setenv("CPPTIFF_GPU_PROFILE", "1", 1);
            const std::string log = dir+"/profile.txt";
            std::fflush(stderr);
            const int was = dup(2);
            err.clear();
            line.clear();
            bool ok = was >= 0 && std::freopen(log.c_str(), "w", stderr) && !gpuReadTiff(reads, false, nullptr, 2, err, lend ? &scratch : nullptr);
            std::fflush(stderr);
            dup2(was, 2);
            close(was);
            if(FILE* f = std::fopen(log.c_str(), "r")){ char b[4096]; for(size_t n; (n = std::fread(b, 1, sizeof b, f)); ) line.append(b, n); std::fclose(f); }
            for(size_t i = 0; i < files.size(); i++){
                const uint16_t* const v = (const uint16_t*)out[i];
                for(uint64_t k = 0; ok && k < files[i].x*files[i].y*files[i].z; k++) ok = v[k] == value(files[i].id, k);
                freeMem(out[i]);
            }
            if(block) freeMem(block);
            return ok;
        };
        const auto sound = [&](){ result(-1, -1, 0, 0, 0, 0, -1); };
        for(const int compression : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE}){
            const std::string name = compression == COMPRESSION_ZSTD ? "zstd" : "deflate", how = name+where;
            const File one{dir+"/"+name+"1.tif", 1, compression}, two{dir+"/"+name+"2.tif", 2, compression}, bad{dir+"/"+name+"3.tif", 3, compression};
            if(!writeFile(one) || !writeFile(two) || !writeFile(bad, true)){ check(false, "the files of "+name); continue; }
            sound();
            check(read({one}, true), how+"a sound file stays on the GPU ", err);
            decodes();
            check(read({one, two}, true), how+"two sound files stay on the GPU ", err);
            const long batches = decodes();
            check(small ? batches > 3 : batches == 1, how+std::to_string(batches)+" batches");
            // (the library's first buffer refused once: the read makes its buffers again of exactly the bytes it needs, and nothing it
            // writes may lie outside those, which strays() counts)
            if(!lend){
                for(const std::vector<File> &files : {std::vector<File>{one}, std::vector<File>{one, two}}){
                    gpuReleaseTiffBuffers();
                    outside += strays();
                    refuse((long)files.size(), 1);
                    const bool ok = read(files, true);
                    refuse(0, 0);
                    const long out = strays();
                    check(ok && !out && has(line, "short of GPU memory"), how+std::to_string(files.size())+" files, buffers of the bytes asked, "+std::to_string(out)+" accesses outside them ", err);
                }
                gpuReleaseTiffBuffers();
                check(read({one, two}, true), how+"sound files after it ", err);
                decodes();
            }
            // (zstd's Huffman trees are followed to the end for a part in lent memory only, whatever the strips' size: such parts refused, for tests)
            for(const uint64_t bytes : std::vector<uint64_t>{one.x*one.rows*2, (uint64_t)2 << 20}){
                const uint64_t rows = bytes/(one.x*2);
                const File strips{dir+"/trees.tif", 5, compression, one.x, 2*rows, 2, rows};     // (few enough for the lent memory)
                const bool all = compression == COMPRESSION_ZSTD && lend;
                if(!writeFile(strips)){ check(false, "the file for the trees"); continue; }
                if(lend) check(read({strips}, true) && has(line, "made its own 0 MiB"), how+"strips of "+std::to_string(bytes)+" bytes in the lent memory ", err+line);
                setenv("CPPTIFF_GPU_TEST_FAIL", "trees:0", 1);
                const bool stays = read({strips}, true);
                unsetenv("CPPTIFF_GPU_TEST_FAIL");
                check(stays != all && (stays || has(err, onCpu)), how+"strips of "+std::to_string(bytes)+" bytes, their trees "+(all ? "" : "not ")+"followed ", err);
                unlink(strips.path.c_str());
            }
            const long inPart = small ? 15 : 32;     // (the strips of the first part)
            struct Case { long which; size_t at, n, size; int status; long from; };
            int number = 0;
            for(const Case &c : std::vector<Case>{{0, 0, 1, 0, 0, -1}, {5, 3, 1, 0, 0, -1}, {7, 9, 1, 0, 0, -1}, {inPart - 1, 0, 16, 0, 0, -1}, {2, 0, 4096, 0, 0, -1}, {3, 0, 16, 0, 0, 1},
                                                  {4, 0, 0, one.x*one.rows*2 + 5, 0, -1}, {4, 0, 0, 0, 11, -1}}){
                const std::string which = "case "+std::to_string(++number);
                result(0, c.which, c.at, c.n, c.size, c.status, c.from);
                check(!read({one}, true) && has(err, onCpu), how+which+": read on the CPU ", err);
                result(0, c.which, c.at, c.n, c.size, c.status, c.from);
                check(read({one}, false), how+which+": the values right ", err);
            }
            // (every file of the call is read on the CPU, whichever part and file it was: the first, second or last batch)
            for(const long b : {0l, 1l, batches - 1}){
                if(b >= batches) continue;
                result(b, 1, 0, 1, 0, 0, -1);
                const bool ok = read({one, two}, false);
                check(ok && has(line, "; 2 read on the CPU instead") && has(line, "'s output failed"), how+"batch "+std::to_string(b)+", both files of a call on the CPU ", err);
            }
            // (and those that end the call: its error names the file, here the call's second one. The end mark is at the end of a buffer of the library's
            // own, and in lent memory after that room)
            const size_t strip = one.x*one.rows*2, front = compression == COMPRESSION_ZSTD ? ctcuda::frontGap(strip) : 0;     // (the room in front of the strips)
            auto endRoom = [&](const long strips){ return lend ? (size_t)ctcuda::endGap : outBuffer()/16*16 - 16 - front - (size_t)strips*(strip + 16); };
            for(const bool all : {false, true}){
                const std::string which = "case "+std::to_string(++number);
                read({one}, true);
                size_t room = endRoom(inPart);
                result(0, inPart - 1, all ? 0 : room + 16, all ? room + 32 : 4, 0, 0, -1);
                const bool right = read({one}, false);
                check(!right && ctcuda::isGpuText(err) && has(err, "The GPU decoder failed on \""+one.path+"\". ") && has(err, ctcuda::startAnewText), how+which+": an error ", err);
                const long last = small ? 64 - 15*(batches - 1) : 64;
                sound();
                read({one, two}, true);
                room = endRoom(last);
                result(batches - 1, last - 1, all ? 0 : room + 16, all ? room + 32 : 4, 0, 0, -1);
                const bool both = read({one, two}, false);
                check(!both && ctcuda::isGpuText(err) && has(err, "The GPU decoder failed on \""+two.path+"\" or another file of this call. ") && has(err, ctcuda::startAnewText), how+which+", two files: an error ", err);
                sound();
            }
            // (nor a size told for a strip that reaches into that mark, though the mark is as it was; one that ends right before it is read on the CPU)
            read({one}, true);
            const size_t mark = lend ? 0 : outBuffer()/16*16 - 16 - front;       // (from the first strip's start)
            for(const size_t told : {mark, mark + 1, ~(size_t)0}){
                if(lend && told != ~(size_t)0) continue;
                result(0, 0, 0, 0, told, 0, -1);
                const bool right = read({one}, false);
                check(told == mark ? right : !right && has(err, "The GPU decoder failed on \""+one.path+"\""), how+"a size of "+std::to_string(told)+" told for a strip"+(told == mark ? ", up to the mark: the values right " : ", into the mark: an error "), err);
            }
            sound();
            for(const std::vector<File> &files : {std::vector<File>{bad}, std::vector<File>{one, bad}}){
                const bool right = read(files, false);
                check(!right && has(err, bad.path) && has(err, "could not be read") && has(err, "The file is damaged. ") && has(err, ctcuda::startAnewText), how+"a damaged file"+(files.size() > 1 ? " beside another" : "")+": ", err);
            }
            // (nvCOMP left no report: nothing of it is known to be wrong, and the error advises nothing)
            setenv("CPPTIFF_GPU_TEST_FAIL", small ? "nvsilent:1" : "nvsilent:0", 1);
            const bool silent = read({bad}, false);
            unsetenv("CPPTIFF_GPU_TEST_FAIL");
            if(!small) check(!silent && has(err, "could not be read") && !has(err, "is damaged") && !has(err, "new process"), how+"a damaged file, no report: ", err);
            check(read({one, two}, true), how+"sound files after it ", err);
            for(const File &f : {one, two, bad}) std::remove(f.path.c_str());
        }
        // Zstd, deflate and LZW files of odd sizes with a short last strip in one call
        const File z{dir+"/z.tif", 4, COMPRESSION_ZSTD, 317, 150, 6, 37}, d{dir+"/d.tif", 5, COMPRESSION_ADOBE_DEFLATE, 211, 131, 6, 29}, l{dir+"/l.tif", 6, COMPRESSION_LZW, 317, 150, 6, 37},
                   lbad{dir+"/lbad.tif", 7, COMPRESSION_LZW, 317, 150, 6, 37};
        const std::string how = "zstd, deflate and LZW"+where;
        if(!writeFile(z) || !writeFile(d) || !writeFile(l) || !writeFile(lbad, true)){ check(false, "the files of "+how); continue; }
        sound();
        decodes();
        check(read({z, d, l}, true), how+"stay on the GPU ", err);
        const long batches = decodes();
        for(long b = 0; b < batches; b++) for(const size_t at : {(size_t)0, (size_t)7, (size_t)8, (size_t)15}){
            // (the fifth strip is a slice's short last one; the last part of 1 MiB has four)
            result(b, small && b + 1 == batches ? 0 : 4, at, 1, 0, 0, -1);
            const bool ok = read({z, d, l}, false);
            check(ok && has(line, "; 3 read on the CPU instead"), how+"batch "+std::to_string(b)+", byte "+std::to_string(at)+": all files on the CPU ", err);
        }
        sound();
        // (the same sizes, the short last strips stored with all their rows: sound files, not refused; the check goes by the whole strip)
        for(const File &f : {z, d, l}){
            File w = f;
            w.path = f.path+".whole.tif";
            w.whole = true;
            const std::string of = (f.compression == COMPRESSION_ZSTD ? "zstd" : f.compression == COMPRESSION_LZW ? "LZW" : "deflate")+where+"last strips stored with all their rows: ";
            if(!writeFile(w)){ check(false, "the file of "+of); continue; }
            check(read({w}, true), of+"stays on the GPU ", err);
            if(f.compression != COMPRESSION_LZW){
                result(0, 4, 0, 1, 0, 0, -1);
                const bool ok = read({w}, false);
                check(ok && has(line, "; 1 read on the CPU instead"), of+"a strip's check failed: on the CPU ", err);
                sound();
                check(read({w}, true), of+"after it ", err);
            }
            std::remove(w.path.c_str());
        }
        // (a damaged LZW file: cpp-tiff's own decoder, no advice about nvCOMP's)
        const bool right = read({lbad}, false);
        check(!right && has(err, "could not be read") && !has(err, "is damaged") && !has(err, "new process"), "a damaged LZW file"+where, err);
        check(read({z, d, l}, true), how+"after it ", err);
        for(const File &f : {z, d, l, lbad}) std::remove(f.path.c_str());
    }
    for(const int compression : {COMPRESSION_ZSTD, COMPRESSION_ADOBE_DEFLATE}){
        // (the mark at the end of a decode buffer of the library's own: made with a quarter more, of the bytes asked in whole 2 MiB, and kept from a part
        // that was smaller. The mark's first byte changed is an error; the last before it is room between the strips and the end mark, and nothing is said)
        const std::string name = compression == COMPRESSION_ZSTD ? "zstd" : "deflate";
        const File small{dir+"/"+name+"5.tif", 1, compression}, more{dir+"/"+name+"6.tif", 1, compression, 512, 256, 9};
        const size_t strip = small.x*small.rows*2, bytes = small.x*small.y*small.z*2, Z = small.z, strips = small.y/small.rows;
        if(!writeFile(small) || !writeFile(more)) check(false, "the files of "+name);
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        setenv("CPPTIFF_GPU_TEST_NO_CPU", "0", 1);
        unsigned long long out = 0;
        setFree((uint64_t)6 << 30);
        const size_t moreBytes = bytes/Z*(Z + 1);
        if(alloc(&out, moreBytes)) check(false, "no output");
        for(const char* const kind : {"fresh", "exact", "kept"}) for(const bool changed : {false, true}){
            const std::string how = name+", a buffer "+kind+(changed ? ", its mark changed" : ", the byte before its mark changed")+": ";
            std::string err;
            auto read = [&](const File &file, const size_t n){
                std::memset((void*)out, 0x33, n);
                err.clear();
                bool ok = !gpuReadTiff({GpuTiffRead{file.path, {}, (void*)out}}, false, nullptr, 2, err);
                for(uint64_t k = 0; ok && k < n/2; k++) ok = ((const uint16_t*)out)[k] == value(1, k);
                return ok;
            };
            const bool exact = !std::strcmp(kind, "exact"), kept = !std::strcmp(kind, "kept");
            const size_t need = (compression == COMPRESSION_ZSTD ? ctcuda::frontGap(strip) : 0) + (kept ? Z + 1 : Z)*strips*(strip + 16) + ctcuda::endGap + 16, twoMiB = (size_t)2 << 20;
            result(-1, -1, 0, 0, 0, 0, -1);
            setFree((uint64_t)6 << 30);
            gpuReleaseTiffBuffers();
            size_t buffer = 0;
            if(kept){ if(!read(small, bytes)) check(false, how, err); buffer = outBuffer(); }
            back(1);
            result(-1, 0, changed ? 16 : 17, 1, 0, 0, -1);
            bool ok = false;
            // (exact: the least memory free in which the whole read has room)
            if(exact) for(uint64_t mb = 6; mb < 24 && buffer != (need + twoMiB - 1)/twoMiB*twoMiB; mb++){ gpuReleaseTiffBuffers(); setFree(mb << 20); leastRoom(); setenv("CPPTIFF_GPU_STRICT", "1", 1); ok = read(small, bytes); buffer = leastRoom() == ~(size_t)0 ? 0 : outBuffer(); }
            else ok = read(kept ? more : small, kept ? moreBytes : bytes);
            setenv("CPPTIFF_GPU_STRICT", "0", 1);
            back(0);
            const size_t was = kept ? buffer : outBuffer();
            check((changed ? !ok && err.find("The GPU decoder failed on") != std::string::npos : ok) && was == outBuffer() && was >= need && (exact ? was == (need + twoMiB - 1)/twoMiB*twoMiB : was%twoMiB != 0),
                  how+std::to_string(outBuffer())+" bytes for "+std::to_string(need)+" ", err);
        }
        result(-1, -1, 0, 0, 0, 0, -1);
        // (the room between the strips and the end mark is whole in the smallest parts too, one strip each with a limit of 1 MiB, with whatever memory is free: or no strip goes to nvCOMP)
        for(const char* const part : {"64", "1"}) for(const char* const strict : {"0", "1"}){
            setenv("CPPTIFF_GPU_PART_MAX_MB", part, 1);
            setenv("CPPTIFF_GPU_STRICT", strict, 1);
            int onGpu = 0, not_ = 0;
            size_t least = ~(size_t)0;
            std::string wrong;
            for(uint64_t kib = 0; kib <= 16384; kib += 64){
                setFree((uint64_t)6 << 30);
                gpuReleaseTiffBuffers();
                std::memset((void*)out, 0x33, bytes);
                setFree(kib << 10);
                leastRoom();
                std::string err;
                bool ok = !gpuReadTiff({GpuTiffRead{small.path, {}, (void*)out}}, false, nullptr, 2, err);
                const bool read = ok;
                for(uint64_t k = 0; ok && k < bytes/2; k++) ok = ((const uint16_t*)out)[k] == value(1, k);
                const size_t room = leastRoom();
                (room == ~(size_t)0 ? not_ : onGpu)++;
                least = std::min(least, room);
                if((room != ~(size_t)0 && room < ctcuda::endGap + 16) || (read ? !ok : *strict == '0')) wrong += " "+std::to_string(kib)+" KiB free: room of "+std::to_string(room)+" "+err.substr(0, 200)+";";
            }
            setenv("CPPTIFF_GPU_STRICT", "0", 1);
            check(wrong.empty() && onGpu && not_, name+", parts of "+part+" MiB at most"+(*strict == '1' ? ", strict" : "")+", 0 to 16 MiB free: "+std::to_string(onGpu)+" reads by the GPU, with "+std::to_string(least)+" bytes or more of end room, "+std::to_string(not_)+" not"+wrong.substr(0, 800));
        }
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        setFree((uint64_t)6 << 30);
        gpuReleaseTiffBuffers();
        freeMem(out);
        std::remove(more.path.c_str());
        std::remove(small.path.c_str());
    }
    const long again = keysAgain();
    outside += strays();
    check(!again, std::to_string(again)+" parts checked with an earlier part's keys, or none");
    check(!outside, std::to_string(outside)+" accesses outside the memory allocated");
    std::printf("%d of %d checks failed\n", failures, total);
    return failures != 0;
}
