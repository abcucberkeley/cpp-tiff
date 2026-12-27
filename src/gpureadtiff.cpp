#include "gpureadtiff.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <system_error>
#include <thread>
#include <omp.h>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include "tiffio.h"
#include "libdeflate.h"
#include "zstd.h"
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "pathutil.h"
#include "tiffdirs.h"
#include "stripdecode.h"
#include "forksafety.h"
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"
// (hidden, as cudaapi.h's: the library would export their inline functions and tables; the standard headers that lender_form.h needs
// stand above that)
#include <condition_variable>
#include <mutex>
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif
#define ZSTDWORK_NAMESPACE cpptiff_forecast
#include "gpu/zstdwork.h"
#define ZSTDCHECK_NAMESPACE cpptiff_zstdcheck
#include "gpu/zstdcheck.h"
#include "gpu/lender_form.h"
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif
#include "apiexport.h"

using namespace ctcuda;
#include "lendask.h"

// (the struct as callers built with 1.10.0's header pass it: a later field takes some of reserved, see there)
static_assert(sizeof(void*) != 8 || (sizeof(GpuTiffScratch) == 112 && offsetof(GpuTiffScratch, lender) == 64 && offsetof(GpuTiffScratch, letGo) == 72 && offsetof(GpuTiffScratch, tellsGivenBack) == 80 && offsetof(GpuTiffScratch, reserved) == 88 &&
                                    sizeof(GpuTiffScratch::Lender) == 112 && offsetof(GpuTiffScratch::Lender, ending) == GpuTiffScratch::LenderLeast),
              "GpuTiffScratch has changed its size or its layout");

namespace {

// A strip or tile as the kernels take it (kernels.cu's Unit: 64 bytes)
struct Unit {
    uint64_t src, out;
    uint32_t slice, row0, col0, rows, cols, pitch, x, y;
    uint16_t samples, plane;
    uint8_t es, swap, predictor, pad[9];
};
static_assert(sizeof(Unit) == 64, "a unit is 64 bytes, as the kernels have it");
const uint64_t hostBit = 1ull << 63;

// The lender passed with a read, null where there is none that this library knows how to ask (GpuTiffScratch's point 15): one of a smaller
// size, without both functions, or of a kind that is none of the four, is not written to
GpuTiffScratch::Lender* lenderOf(const GpuTiffScratch* s){
    GpuTiffScratch::Lender* const l = s ? s->lender : nullptr;
    return l && l->size >= GpuTiffScratch::LenderLeast && l->lend && l->back && l->kind <= 3 ? l : nullptr;
}

// How a unit's stored bytes become its decoded ones: as they are, by nvCOMP, by the GPU's LZW decoder (kernels.cu's
// ct_lzw), or on the host
enum How : uint8_t { Raw = 0, GpuZstd = 1, GpuDeflate = 2, Host = 3, GpuLzw = 4 };
// (kinds of GPU-decoded streams: nvCOMP's codecs, then the LZW kernel's)
const int LzwKind = NCodecs, NKinds = NCodecs + 1;

// Whether the GPU decodes LZW (kernels.cu's ct_lzw; CPPTIFF_GPU_LZW=0: the host does)
bool gpuLzw(){
    static const bool on = [](){
        const char* e = std::getenv("CPPTIFF_GPU_LZW");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return on;
}

// A unit as planned: where its stored bytes are in the file, how they are decoded, and where its bytes go
// in its part's staging (stored ones, or for a unit decoded on the host its decoded ones) and nvCOMP's output
// (decoded: the bytes it decodes to, or the most, the room nvCOMP is given; least: the bytes of the image's rows in it. The two differ
// only for a slice's short last strip that nvCOMP decodes: some writers store it with all the rows of the others, and nothing in the
// file says so)
struct Planned {
    Unit u;
    uint64_t at = 0, stored = 0, decoded = 0, least = 0, dir = 0;
    uint32_t read = 0, strile = 0;
    How how = Raw;
    bool tiled = false;
    // (such a short last strip that the host decodes, so that it takes none of that room, see tailsToHost: how the GPU was to decode it, Raw for every
    // other strip; and whether its decoded bytes are the image's as they are, with no predictor or byte order to undo)
    How was = Raw;
    bool plain = false;
    uint64_t stage = 0, decOff = 0;
};

// The bytes that strip q takes where it is decoded on the GPU, and those that its stored bytes must decode to at least
uint64_t roomOf(const Planned &q){ return q.decoded; }
uint64_t wantedOf(const Planned &q){ return q.least; }

// A lending call's one look at the free memory in the short second (shortSecondRule's ShortAsk), shared by its reads and
// made by the first of their planning threads that meets an unstarted nvCOMP codec there: whether it holds each
// decompressor's start (0 zstd's, 1 deflate's)
struct ShortLook {
    std::mutex m;
    bool asked = false;
    bool fits[2] = {false, false};
};

struct ReadState {
    const GpuTiffRead* r = nullptr;
    TiffInfo info;
    uint64_t start = 0, z = 0, es = 0, bytes = 0;
    bool cpu = false;          // read on the CPU and copied
    std::string strictWhy;     // (CPPTIFF_GPU_STRICT: why its zstd or deflate strips would be decoded on the host)
    bool startShort = false;   // (strips of it planned for the host as nvCOMP's start is short of GPU memory: nvShortNow)
    bool lending = false;      // (its call is passed lent memory, GpuTiffScratch keep or not: see nvcompFor)
    ShortLook* shortLook = nullptr;  // (the call's, see ShortLook and nvcompFor)
};

// Each thread's handles of the files, opened when needed: at most handlesPerThread at a time (the one used longest ago
// closed for a new one), and a read's closed once its units are read, so that a batch of many files keeps few open (one
// a file and thread until the call ended made batches of a thousand files with 16 threads run out of file descriptors,
// at a limit of 1024 a process, and then their reads on the CPU failed too)
const size_t handlesPerThread = 4;
struct Handles {
    struct Open { uint32_t read; TIFF* tif; };
    std::vector<std::vector<Open>> h;          // (each thread's, the one used last at the back)
    std::vector<std::vector<uint8_t>> raw;
    const std::vector<ReadState>& reads;
    Handles(int threads, const std::vector<ReadState>& r) : h(threads), raw(threads), reads(r){}
    ~Handles(){ closeAll(); }
    TIFF* get(int t, uint32_t read){
        std::vector<Open> &v = h[(size_t)t];
        for(size_t i = v.size(); i-- > 0;)
            if(v[i].read == read){
                const Open o = v[i];
                v.erase(v.begin() + (std::ptrdiff_t)i);
                v.push_back(o);
                return o.tif;
            }
        if(v.size() >= handlesPerThread){
            TIFFClose(v.front().tif);
            v.erase(v.begin());
        }
        TIFF* x = tiffOpenPath(reads[read].r->fileName.c_str(), "rm");
        if(x) v.push_back(Open{read, x});
        return x;
    }
    // (outside parallel regions)
    void close(uint32_t read){
        for(auto &v : h)
            for(size_t i = v.size(); i-- > 0;)
                if(v[i].read == read){ TIFFClose(v[i].tif); v.erase(v.begin() + (std::ptrdiff_t)i); }
    }
    void closeAll(){
        for(auto &v : h){ for(const Open &o : v) TIFFClose(o.tif); v.clear(); }
    }
};

// a*b, or false when it does not fit in 64 bits
bool mulFits(uint64_t a, uint64_t b, uint64_t &p){
    if(a && b > ~0ull/a) return false;
    p = a*b;
    return true;
}

// ---- zstd frames checked before nvCOMP decodes them (cpp-zarr's zstdFrameOk, src/gpureadzarr.cpp there)

uint32_t rd32(const uint8_t* p){ uint32_t v; memcpy(&v, p, 4); return v; }

// Bits of a byte range from its start, lowest first, as zstd writes its table descriptions; bits
// past the end read as 0
struct Bits {
    const uint8_t* p;
    uint64_t n, at;
    uint32_t peek(const int k) const {
        uint64_t w = 0;
        for(uint64_t i = 0; i < 5 && (at >> 3)+i < n; i++) w |= (uint64_t)p[(at >> 3)+i] << (8*i);
        return (uint32_t)((w >> (at & 7)) & ((uint64_t(1) << k)-1));
    }
    uint32_t get(const int k){ const uint32_t v = peek(k); at += (uint64_t)k; return v; }
};

// Whether bytes start a zstd FSE table description (RFC 8878 4.1.1) that zstd accepts: an
// accuracy log of at most maxLog, probabilities that add up, symbols up to maxSymbol; used, its
// bytes; codes, those it has, a bit each (under 64)
bool fseTableOk(const uint8_t* p, const uint64_t n, const int maxLog, const int maxSymbol, uint64_t &used, uint64_t &codes){
    Bits r{p, n, 0};
    const int log = (int)r.get(4)+5;
    if(log > maxLog) return false;
    codes = 0;
    int remaining = (1 << log)+1, threshold = 1 << log, nbBits = log+1, symbol = 0;
    bool zero = false;
    while(true){
        if(zero){
            // (symbols of probability 0 after one: 2-bit counts of more, 3 meaning more follow)
            uint32_t k;
            do{ k = r.get(2); symbol += (int)k; } while(k == 3 && symbol <= maxSymbol);
            if(symbol > maxSymbol) return false;
        }
        const int max = (2*threshold-1)-remaining;
        const uint32_t v = r.peek(nbBits);
        int count;
        if((int)(v & (uint32_t)(threshold-1)) < max){ count = (int)(v & (uint32_t)(threshold-1)); r.at += (uint64_t)(nbBits-1); }
        else{
            count = (int)(v & (uint32_t)(2*threshold-1));
            if(count >= threshold) count -= max;
            r.at += (uint64_t)nbBits;
        }
        count--;
        remaining -= count >= 0 ? count : -count;
        if(count && symbol < 64) codes |= (uint64_t)1 << symbol;
        symbol++;
        zero = count == 0;
        if(remaining < threshold){
            if(remaining <= 1) break;
            int hb = 0;
            while((2 << hb) <= remaining) hb++;
            nbBits = hb+1;
            threshold = 1 << hb;
        }
        if(symbol > maxSymbol) break;
    }
    if(remaining != 1 || symbol > maxSymbol+1) return false;
    used = (r.at+7)/8;
    return used <= n;
}

// What a zstd frame's blocks have set up for the blocks after them
struct ZstdFrameState { bool huffman = false, seqTables = false; cpptiff_zstdcheck::SeqTables tables; cpptiff_zstdcheck::Reach allows; };

// What a frame's headers tell of it: how much room its offsets and lengths ask for, and the bytes that it makes, least to most
struct ZstdAllows { cpptiff_zstdcheck::Reach reach; uint64_t least = 0, most = 0; };

// Whether a compressed zstd block (RFC 8878 3.1.1.3) is laid out as zstd decodes it: its literals
// section (the header, a Huffman tree description that zstd accepts, the streams' sizes and end
// marks) and its sequences section (their number, a mode and table description for each kind of
// symbol, the bitstream's end mark), within the block, and no more output than a block holds.
// most: the bytes that the frame makes at most. st.allows: the room that the block asks for, added up
bool zstdBlockOk(const uint8_t* b, const uint64_t size, const uint64_t blockMax, const uint64_t most, ZstdFrameState &st, const bool trees){
    const uint8_t* const end = b+size;
    // ---- literals
    const int ltype = b[0] & 3, sf = (b[0] >> 2) & 3;
    uint64_t regen = 0, comp = 0, hdr = 0;
    if(ltype <= 1){
        if(sf == 0 || sf == 2){ hdr = 1; regen = b[0] >> 3; }
        else if(sf == 1){ hdr = 2; if(size < 2) return false; regen = (b[0] >> 4) | ((uint64_t)b[1] << 4); }
        else{ hdr = 3; if(size < 3) return false; regen = (b[0] >> 4) | ((uint64_t)b[1] << 4) | ((uint64_t)b[2] << 12); }
        comp = ltype == 0 ? regen : 1;
    }
    else{
        hdr = sf <= 1 ? 3 : sf == 2 ? 4 : 5;
        if(size < hdr) return false;
        uint64_t v = 0;
        for(uint64_t k = 0; k < hdr; k++) v |= (uint64_t)b[k] << (8*k);
        v >>= 4;
        const int bits = sf <= 1 ? 10 : sf == 2 ? 14 : 18;
        regen = v & ((uint64_t(1) << bits)-1);
        comp = (v >> bits) & ((uint64_t(1) << bits)-1);
    }
    if(regen > blockMax || hdr+comp > size) return false;
    if(ltype >= 2){
        const uint8_t* l = b+hdr;
        uint64_t tree = 0;
        if(ltype == 2){
            // the Huffman tree description: FSE-compressed weights, or 4-bit weights
            if(comp < 1) return false;
            const uint8_t h = l[0];
            if(h < 128){
                uint64_t used = 0;
                uint64_t codes = 0;
                if(h == 0 || 1+(uint64_t)h > comp || !(trees ? cpptiff_zstdcheck::fseWeightsOk(l+1, h) : fseTableOk(l+1, h, 6, 255, used, codes))) return false;
                tree = 1+(uint64_t)h;
            }
            else{
                const uint64_t nw = (uint64_t)h-127, nb = (nw+1)/2;
                if(1+nb > comp) return false;
                uint32_t total = 0, ones = 0;
                for(uint64_t i = 0; i < nw; i++){
                    const uint32_t w = (i & 1) ? (l[1+i/2] & 15) : (l[1+i/2] >> 4);
                    if(w > 12) return false;
                    if(w) total += (1u << w) >> 1;
                    ones += w == 1;
                }
                if(!total) return false;
                int hb = 0;
                while((2u << hb) <= total) hb++;
                if(hb+1 > 12) return false;
                const uint32_t rest = (1u << (hb+1))-total;
                if(rest & (rest-1)) return false;           // (the last weight's share: a power of 2)
                if(rest == 1) ones++;
                if(ones < 2 || (ones & 1)) return false;
                tree = 1+nb;
            }
            st.huffman = true;
        }
        else if(!st.huffman) return false;                  // (treeless, with no tree before it)
        const uint8_t* q = l+tree;
        const uint64_t streams = comp-tree;
        if(sf == 0){
            if(streams < 1 || q[streams-1] == 0) return false;
        }
        else{
            if(streams < 10 || regen < 6) return false;
            const uint64_t s1 = q[0] | ((uint64_t)q[1] << 8), s2 = q[2] | ((uint64_t)q[3] << 8), s3 = q[4] | ((uint64_t)q[5] << 8);
            if(!s1 || !s2 || !s3 || 6+s1+s2+s3 >= streams) return false;
            const uint64_t ends[4] = {6+s1, 6+s1+s2, 6+s1+s2+s3, streams};
            for(const uint64_t e : ends) if(q[e-1] == 0) return false;
        }
    }
    // ---- sequences
    const uint8_t* s = b+hdr+comp;
    if(s >= end) return false;
    uint64_t nseq = *s++;
    if(nseq == 0xff){
        if(s+2 > end) return false;
        nseq = s[0]+((uint64_t)s[1] << 8)+0x7f00;
        s += 2;
    }
    else if(nseq > 0x7f){
        if(s >= end) return false;
        nseq = ((nseq-0x80) << 8)+*s++;
    }
    if(nseq == 0){ st.allows.block(regen, 0, st.tables, 0); return s == end; }
    // (every sequence makes at least 3 bytes)
    if(regen+3*nseq > blockMax) return false;
    if(s >= end || (*s & 3)) return false;
    const uint8_t modes = *s++;
    static const int maxLog[3] = {9, 8, 9}, maxSym[3] = {35, 31, 52};
    using namespace cpptiff_zstdcheck;
    SeqTable* const tables[3] = {&st.tables.literals, &st.tables.offsets, &st.tables.matches};
    for(int k = 0; k < 3; k++){
        const int mode = (modes >> (6-2*k)) & 3;
        if(mode == 3){ if(!st.seqTables) return false; continue; }   // (repeats a table no block had)
        SeqTable &t = *tables[k];
        t.set(mode == 0 ? SeqTable::Predefined : mode == 1 ? SeqTable::OneCode : SeqTable::Described, s, (uint64_t)(end-s));
        uint64_t names = 0;
        if(mode == 0) names = ((uint64_t)2 << (k == Offsets ? 28 : maxSym[k])) - 1;
        else if(mode == 1){
            if(s >= end || *s > maxSym[k]) return false;
            names = (uint64_t)1 << *s++;
        }
        else{
            uint64_t used = 0;
            if(!fseTableOk(s, (uint64_t)(end-s), maxLog[k], maxSym[k], used, names)) return false;
            s += used;
        }
        t.names((SeqKind)k, names);
    }
    st.seqTables = true;
    if(s >= end || end[-1] == 0) return false;
    // (the predefined offsets' highest code names 512 MiB, whatever the block's sequences use: theirs are read, all of them, or the block is refused)
    uint64_t codes = 0;
    if(st.tables.offsets.kind == SeqTable::Predefined &&
       !walkSequences<Walk::Offsets>(s, (uint64_t)(end-s), nseq, st.tables.literals, st.tables.offsets, st.tables.matches, most, codes, nullptr)) return false;
    st.allows.block(regen, nseq, st.tables, codes);
    return true;
}

// Whether a zstd stream is one whole frame that decodes to `least` to `room` bytes (the same but for a short last strip,
// see Planned), as far as its structure tells: nvCOMP does not check its input, so frames are checked first. Checked: the
// magic number, the header (reserved bits, no dictionary, a window of at most 128 MiB, the content
// size when it is there), every block's type and size and a compressed block's layout
// (zstdBlockOk), and that the blocks end where the stream does. (Damage inside entropy-coded data
// can still get through: what only decoding finds.) A stream that fails is read by the CPU reader,
// which reports the damage. In cpp-tiff a frame with a content checksum (XXH64) fails too: nvCOMP
// does not check it and libtiff's zstd decoder does, so such frames are read on the CPU, which
// finds damage the checksum shows (libtiff, cpp-tiff's writer and nvCOMP write frames without one).
// work: what the frame holds, counted by zstdwork.h's addFrame, for nvCOMP's temporary memory (zstdWorkNeed). A frame it
// does not understand fails here too: a file with a frame whose need is not known is read on the CPU.
// trees: whether its Huffman trees of coded weights are followed to the end too (zstdcheck.h), not only their tables' descriptions
// allows: the room that the frame asks for around its place (Reach::staysIn), for a frame that is fine so far
bool zstdFrameOk(const uint8_t* p, const uint64_t n, const uint64_t least, const uint64_t room, cpptiff_forecast::Work &work, const bool trees, ZstdAllows &allows){
    if(n < 9 || rd32(p) != 0xFD2FB528u) return false;
    const uint8_t fhd = p[4];
    if(fhd & 0x08) return false;                               // (reserved)
    const int fcsFlag = fhd >> 6, single = (fhd >> 5) & 1, checksum = (fhd >> 2) & 1, did = fhd & 3;
    if(did) return false;                                      // (a dictionary)
    if(checksum) return false;                                 // (a content checksum: the CPU checks it)
    uint64_t q = 5;
    uint64_t window = 0, said = 0;                             // (said: the content size, if fcsBytes)
    if(!single){
        const uint8_t wd = p[q++];
        const uint64_t e = wd >> 3, m = wd & 7;
        window = (uint64_t(1) << (10+e)) + ((uint64_t(1) << (10+e))/8)*m;
        if(10+e > 27) return false;
    }
    const int fcsBytes = fcsFlag == 0 ? (single ? 1 : 0) : fcsFlag == 1 ? 2 : fcsFlag == 2 ? 4 : 8;
    if(q+fcsBytes > n) return false;
    if(fcsBytes){
        uint64_t fcs = 0;
        for(int k = 0; k < fcsBytes; k++) fcs |= (uint64_t)p[q+k] << (8*k);
        if(fcsBytes == 2) fcs += 256;
        if(fcs < least || fcs > room) return false;
        said = fcs;
        if(single) window = fcs;
    }
    q += fcsBytes;
    const uint64_t blockMax = std::min<uint64_t>(window ? window : (uint64_t(1) << 17), uint64_t(1) << 17);
    uint64_t made = 0, upTo = 0;                               // (decoded bytes known, and at most)
    bool exact = true;                                         // (no compressed block: made is all there is)
    ZstdFrameState st;
    while(true){
        if(q+3 > n) return false;
        const uint32_t h = (uint32_t)p[q] | ((uint32_t)p[q+1] << 8) | ((uint32_t)p[q+2] << 16);
        q += 3;
        const int last = h & 1, type = (h >> 1) & 3;
        const uint64_t size = h >> 3;
        if(type == 3) return false;                            // (reserved)
        if(type == 0){                                         // raw
            if(size > blockMax || q+size > n) return false;
            st.allows.bytes(size); q += size; made += size; upTo += size;
        }
        else if(type == 1){                                    // one byte, repeated
            if(size > blockMax || q+1 > n) return false;
            st.allows.bytes(size); q += 1; made += size; upTo += size;
        }
        else{                                                  // compressed
            if(size == 0 || size > blockMax || q+size > n || !zstdBlockOk(p+q, size, blockMax, fcsBytes ? said : room, st, trees)) return false;
            q += size;
            upTo += blockMax;
            exact = false;
        }
        if(made > (fcsBytes ? said : room)) return false;
        if(last) break;
    }
    // (no checksum follows: frames with one were refused above)
    if(q != n || upTo < (fcsBytes ? said : least)) return false;
    allows.reach = st.allows;
    allows.least = fcsBytes ? said : least;
    allows.most = fcsBytes ? said : room;
    return cpptiff_forecast::addFrame(work, p, (size_t)n, fcsBytes ? said : exact ? made : room);
}

// Whether such a frame's sequences, followed, make the bytes it is to make (followFrame; of a frame that does not say
// its size, least or most: a file's last strip can have either). It asks for no room then. The
// tables, 50 KB, for the call alone: neither on the stack nor kept with a thread, whose stack would then hold them in
// a program linked to the library, in each of its threads. (No memory for them: false, and the read goes to the CPU)
bool zstdFollowed(const uint8_t* const p, const uint64_t n, ZstdAllows &allows){
    const std::unique_ptr<cpptiff_zstdcheck::FollowTables> tables(new(std::nothrow) cpptiff_zstdcheck::FollowTables());
    if(!tables) return false;
    cpptiff_zstdcheck::Followed made;
    const auto comesOut = [&](const uint64_t size){ return cpptiff_zstdcheck::followFrame(p, n, size, *tables, 0, &made); };
    if(!(allows.least < allows.most && comesOut(allows.least)) && !comesOut(allows.most)) return false;
    allows.reach.front = 0;
    allows.reach.most = made.at;
    return true;
}

// Such a short last strip (Planned::was) decoded straight from its stored bytes into dst, which has room for the image's rows: 288 strips of one row in
// 1.1 ms by one thread, where libtiff, which changes to each one's directory first, takes 5. False where it is not just those rows, or has anything else
// to undo, or is damaged: libtiff decodes it then, and its values, or its error, are the ones that the CPU reader gives
bool tailDecoded(TIFF* tif, const Planned &q, uint8_t* dst, std::vector<uint8_t> &raw){
    if(!q.plain) return false;
    // (nothing may be thrown out of the loop over the strips)
    try{ if(raw.size() < q.stored) raw.resize(q.stored); }
    catch(const std::exception&){ return false; }
    thandle_t h = TIFFClientdata(tif);
    if(TIFFGetSeekProc(tif)(h, (toff_t)q.at, SEEK_SET) != (toff_t)q.at || (uint64_t)TIFFGetReadProc(tif)(h, raw.data(), (tmsize_t)q.stored) != q.stored) return false;
    if(q.was == GpuZstd){
        cpptiff_forecast::Work w;
        ZstdAllows allows;
        return zstdFrameOk(raw.data(), q.stored, q.least, q.least, w, false, allows) && ZSTD_decompress(dst, (size_t)q.least, raw.data(), (size_t)q.stored) == (size_t)q.least;
    }
    libdeflate_decompressor* const d = libdeflate_alloc_decompressor();
    const bool ok = d && libdeflate_zlib_decompress(d, raw.data(), (size_t)q.stored, dst, (size_t)q.least, nullptr) == LIBDEFLATE_SUCCESS;
    libdeflate_free_decompressor(d);
    return ok;
}

// The version whose line of zstdwork.h's table gives the frames' shares for the nvCOMP loaded; 0 for a build the table was
// not compared with, whose shares are half as much again as its newest line says (workBytes of version 0)
uint32_t zstdCountVersion(const Api* a){
    return testHook("nvcount", 0) ? 0 : cpptiff_forecast::versionTried(a->nvcompNumber, a->nvcompBuild);
}

// The temporary memory to give nvCOMP for zstd frames: asked, what it names from the frames' sizes alone, or counted, the
// sum of the frames' own shares, if that is more. asked is no upper bound: frames of many short sequences, as levels 16 to
// 22 make of smooth or dithered data with a little noise, take up to 2.1 times as much
size_t zstdWorkNeed(const size_t asked, const uint64_t counted){
    return std::max<size_t>(asked, (size_t)counted);
}

// Directory dir current on tif, read straight from where the walk found it
bool toDirectory(TIFF* tif, uint64_t dir, const TiffInfo &info){
    if(TIFFCurrentDirectory(tif) == (tdir_t)dir) return true;
    if(dir < info.offsets.size()) _TIFFCheckDirNumberAndOffset(tif, (tdir_t)dir, info.offsets[dir]);
    return TIFFSetDirectory(tif, (tdir_t)dir) != 0;
}

Unit unitFor(void* out, uint64_t slice, uint64_t row0, uint64_t col0, uint64_t rows, uint64_t cols, uint64_t pitch,
             uint64_t x, uint64_t y, uint64_t samples, uint16_t plane, uint64_t es, bool swap, uint16_t predictor){
    Unit u;
    std::memset(&u, 0, sizeof(u));
    u.out = (uint64_t)(uintptr_t)out;
    u.slice = (uint32_t)slice; u.row0 = (uint32_t)row0; u.col0 = (uint32_t)col0; u.rows = (uint32_t)rows; u.cols = (uint32_t)cols;
    u.pitch = (uint32_t)pitch; u.x = (uint32_t)x; u.y = (uint32_t)y; u.samples = (uint16_t)samples; u.plane = plane;
    u.es = (uint8_t)es; u.swap = swap ? 1 : 0; u.predictor = (uint8_t)predictor;
    return u;
}

// The units of read ri: its slices' strips or tiles (or, for an ImageJ stack, blocks of its slices' rows) and how
// each is decoded; false for a file the GPU path does not take (it is then read on the CPU)
// The file's size in bytes
uint64_t fileSizeOf(TIFF* tif){
    return (uint64_t)TIFFGetSizeProc(tif)(TIFFClientdata(tif));
}

// Whether nvCOMP can decompress codec for this read on a GPU of compute capability cc: loaded (the first time it is
// needed), with that codec, and able to run there (nvcompRunsOn); if not, the note on stderr, or with
// CPPTIFF_GPU_STRICT a note in rs of why not, which fails the read if the GPU path takes it
// (ShortLook's look, made once for the call: false without one)
static bool shortLookFits(const Api* a, Ctx &c, ShortLook* sa, const int k){
    if(!sa) return false;
    std::lock_guard<std::mutex> g(sa->m);
    if(!sa->asked){
        sa->asked = true;
        CtxScope scope(a, c.ctx);
        const uint64_t f = scope.pushed ? askFreeMemory(a, c) : 0;
        if(scope.pushed) for(int j = 0; j < 2; j++) sa->fits[j] = startFits(f, nvStartNeed(c, j == 0));
    }
    return sa->fits[k];
}

bool nvcompFor(const Api* a, ReadState &rs, bool strict, std::mutex &m, Ctx &c, Codec codec){
    std::string why;
    bool cannotStart = false;
    if(nvcomp(a, &why) && nvcompRunsOn(a, c.cc, why)){
        // (a decompressor whose start failed in this context for want of GPU memory: nvCOMP keeps that, see Ctx::nvZstd)
        cannotStart = a->decompressAsync[codec] && nvDecState(c, codec).load() == NvCannotStart;
        // (a decompressor not started here while its start was found short of GPU memory in the last second: decoded on
        // the host, the driver not asked again, see nvShortFor)
        // (but a call that lends, see shortSecondRule: one not yet asked for the give-back goes through, and is asked once;
        // any other, the free memory asked once for the call (ShortLook), with the call's context pushed: nvCOMP's start
        // planned where it holds the start, as the call made again after a give-back finds. Only by a call worth it, so once
        // its strips are known (readBody); with CPPTIFF_GPU_STRICT here, by the first planning thread that needs it)
        int rule = ShortHost;
        if(a->decompressAsync[codec] && !cannotStart && nvDecState(c, codec).load() == NvNotUsed && nvShortNow(c) &&
           (rule = shortSecondRule(c, rs.lending, codec == Zstd ? 0 : 1)) != ShortGoThrough &&
           !(rule == ShortAsk && (!strict || shortLookFits(a, c, rs.shortLook, codec == Zstd ? 0 : 1)))){
            const uint64_t shortNeed = c.nvShortNeed.load(std::memory_order_relaxed);
            why = nvStartShortWhy(shortNeed, shortNeed, c.nvShortFree.load(std::memory_order_relaxed));
            std::lock_guard<std::mutex> g(m);
            if(strict){
                if(rs.strictWhy.empty()) rs.strictWhy = "\""+rs.r->fileName+"\": its zstd or deflate strips would be decoded on the host, since "+why+" (CPPTIFF_GPU_STRICT)";
            }
            else{
                rs.startShort = true;
                noteHostDecodeForMemory(why, codec == Zstd ? "zstd" : "deflate");
            }
            return false;
        }
        if(a->decompressAsync[codec] && !cannotStart) return true;
        // (only deflate's can be missing: an nvCOMP without zstd's decompression is not loaded)
        why = cannotStart ? nvCannotStartWhy(codec == Zstd ? "zstd decompressor" : "deflate decompressor")
                          : "the nvCOMP loaded ("+a->nvcompPath+", version "+a->nvcompVersion+") does not decompress deflate";
    }
    if(strict){
        std::lock_guard<std::mutex> g(m);
        if(rs.strictWhy.empty()) rs.strictWhy = "\""+rs.r->fileName+"\": its zstd or deflate strips would be decoded on the host, since nvCOMP is not available ("+why+") (CPPTIFF_GPU_STRICT)";
    }
    // (an nvCOMP loaded that lacks deflate's decompression: only deflate strips go to the CPU)
    else noteNoNvcomp(why, cannotStart ? (codec == Zstd ? "GPU reads on that GPU decode zstd strips" : "GPU reads on that GPU decode deflate strips")
                           : nvcompLoaded() && !a->decompressAsync[codec] ? "GPU reads decode deflate strips" : nullptr);
    return false;
}

// (seen: whether a thread waited for storage here)
bool planRead(ReadState &rs, uint32_t ri, const Api* a, Ctx &c, Handles &hs, int threads, bool strict, std::vector<Planned> &units, StorageSeen &seen){
    // (for tests, CPPTIFF_GPU_TEST_FAIL=cpuread:0: the read read on the CPU and copied into out, see callercopy)
    if(testHook("cpuread", 0)) return false;
    const TiffInfo &info = rs.info;
    const uint64_t x = info.x, y = info.y, spp = info.samples, es = rs.es, bits = info.bits;
    const uint64_t rowElems = x*spp, sliceBytes = y*rowElems*es;   // (rs.bytes, of which these are factors, fits in 64 bits)
    void* const out = rs.r->out;
    if(info.imageJ){
        // One directory, and the slices back to back from its strip's offset (see readTiffParallelImageJ): in blocks
        // of whole rows of at most 64 MB, so that a big slice spreads over parts
        const StorageSeen::Share share(seen);
        TIFF* tif = hs.get(0, ri);
        uint64_t* offsets = nullptr;
        if(!tif || unreadable(tif, info.sampleFormat, rs.r->fileName.c_str()) || !TIFFGetField(tif, TIFFTAG_STRIPOFFSETS, &offsets) || !offsets) return false;
        const bool swap = es > 1 && TIFFIsByteSwapped(tif);
        const uint64_t data = offsets[0];
        // (rows of more elements than a unit holds in 32 bits: the CPU reader's)
        if(rowElems > 0xFFFFFFFFull) return false;
        // (a stack cut short, or an offset past its end: the CPU reader's error, here without its sum overflowing,
        // which an offset near 2^64 made wrap to a place inside the file)
        const uint64_t fileSize = fileSizeOf(tif), endSlice = rs.start + rs.z;
        uint64_t need = 0;
        if(data > fileSize || !mulFits(endSlice, sliceBytes, need) || need > fileSize - data)
            throw Fail("File \""+rs.r->fileName+"\" ends before its image data does");
        const uint64_t blockRows = std::max<uint64_t>(1, std::min<uint64_t>(y, ((uint64_t)64 << 20)/std::max<uint64_t>(1, rowElems*es)));
        for(uint64_t k = 0; k < rs.z; k++)
            for(uint64_t r0 = 0; r0 < y; r0 += blockRows){
                Planned p;
                const uint64_t rows = std::min(blockRows, y - r0);
                p.u = unitFor(out, k, r0, 0, rows, x, rowElems, x, y, spp, 0xFFFF, es, swap, 1);
                p.at = data + (rs.start + k)*sliceBytes + r0*rowElems*es;
                p.stored = p.decoded = p.least = rows*rowElems*es;
                p.read = ri;
                p.how = Raw;
                units.push_back(p);
            }
        return true;
    }
    // Each directory's strips or tiles, the directories shared out between the threads
    std::vector<std::vector<Planned>> per(rs.z);
    std::atomic<int> bad{0};
    std::mutex strictM;
    // (each thread's share ends before the loop's barrier)
    #pragma omp parallel num_threads(threads)
    {
    StorageSeen::Share share(seen, true);
    #pragma omp for schedule(dynamic, 1) nowait
    for(int64_t k = 0; k < (int64_t)rs.z; k++){
        if(bad) continue;
        share.begin();
        const int t = omp_get_thread_num();
        TIFF* tif = hs.get(t, ri);
        const uint64_t dir = rs.start + (uint64_t)k;
        if(!tif || !toDirectory(tif, dir, info)){ bad = 1; continue; }
        const uint64_t fileSize = fileSizeOf(tif);
        uint32_t w = 0, h = 0;
        uint16_t b = 1, s = 1, comp = COMPRESSION_NONE, pred = PREDICTOR_NONE, fill = FILLORDER_MSB2LSB, pc = PLANARCONFIG_CONTIG;
        TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
        TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
        TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &b);
        TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &s);
        TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &comp);
        // (only codecs with a predictor have the tag: asked of others, libtiff reports an error)
        if(comp != COMPRESSION_NONE) TIFFGetFieldDefaulted(tif, TIFFTAG_PREDICTOR, &pred);
        TIFFGetFieldDefaulted(tif, TIFFTAG_FILLORDER, &fill);
        TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &pc);
        // (a directory of another size or type: the CPU reader's to report)
        if(w != x || h != y || b != bits || s != spp || unreadable(tif, info.sampleFormat)){ bad = 1; continue; }
        const bool planar = spp > 1 && pc == PLANARCONFIG_SEPARATE, tiled = TIFFIsTiled(tif);
        const bool byteSwapped = es > 1 && TIFFIsByteSwapped(tif);
        How gpuHow = Host;
        const bool kernelsTake = fill == FILLORDER_MSB2LSB && (pred == PREDICTOR_NONE || pred == PREDICTOR_HORIZONTAL);
        if(kernelsTake){
            if(comp == COMPRESSION_NONE) gpuHow = Raw;
            // (zstd and deflate: by nvCOMP, loaded when first needed; without it decoded on the host)
            else if(comp == COMPRESSION_ZSTD && nvcompFor(a, rs, strict, strictM, c, Zstd)) gpuHow = GpuZstd;
            else if((comp == COMPRESSION_ADOBE_DEFLATE || comp == COMPRESSION_DEFLATE) && nvcompFor(a, rs, strict, strictM, c, Deflate))
                gpuHow = GpuDeflate;
        }
        const uint64_t planes = planar ? spp : 1, unitSpp = planar ? 1 : spp;
        uint32_t tw = 0, th = 0, rps32 = 0;
        uint64_t across = 1, perPlane = 1, rps = 1;
        if(tiled){
            TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
            TIFFGetField(tif, TIFFTAG_TILELENGTH, &th);
            // (a tile's bytes, and its row's elements, which a unit holds in 32 bits: a damaged tile size is the CPU
            // reader's to report)
            uint64_t tileElems = 0, tileBytes = 0;
            if(!tw || !th || (uint64_t)tw*unitSpp > 0xFFFFFFFFull || !mulFits((uint64_t)tw*unitSpp, th, tileElems) ||
               !mulFits(tileElems, es, tileBytes)){ bad = 1; continue; }
            across = (x + tw - 1)/tw;
            perPlane = across*((y + th - 1)/th);
        }
        else{
            TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rps32);
            rps = std::min<uint64_t>(std::max<uint64_t>(rps32, 1), y);
            perPlane = (y + rps - 1)/rps;
        }
        const uint64_t n = perPlane*planes;
        if(n != (uint64_t)(tiled ? TIFFNumberOfTiles(tif) : TIFFNumberOfStrips(tif))){ bad = 1; continue; }
        if(kernelsTake && comp == COMPRESSION_LZW && gpuLzw()) gpuHow = GpuLzw;
        std::vector<Planned> &list = per[(size_t)k];
        list.reserve((size_t)n);
        for(uint64_t i = 0; i < n; i++){
            Planned p;
            const uint64_t plane = i/perPlane, j = i % perPlane;
            uint64_t row0, col0, rows, cols, pitch, decoded, whole;
            if(tiled){
                row0 = (j/across)*th;
                col0 = (j % across)*tw;
                rows = std::min<uint64_t>(th, y - row0);
                cols = std::min<uint64_t>(tw, x - col0);
                pitch = (uint64_t)tw*unitSpp;
                decoded = whole = (uint64_t)th*pitch*es;
            }
            else{
                row0 = j*rps;
                col0 = 0;
                rows = std::min<uint64_t>(rps, y - row0);
                cols = x;
                pitch = x*unitSpp;
                decoded = rows*pitch*es;
                whole = rps*pitch*es;
                // (rows of more elements than a unit holds in 32 bits: the CPU reader's)
                if(pitch > 0xFFFFFFFFull){ bad = 1; break; }
            }
            p.at = TIFFGetStrileOffset(tif, (uint32_t)i);
            p.stored = TIFFGetStrileByteCount(tif, (uint32_t)i);
            How how = gpuHow;
            // (a short or empty uncompressed strip, or an empty compressed one: libtiff's to decode; a strip that decodes
            // to more than the GPU's LZW decoder takes, see kernels.cu, is decoded on the host)
            if(!p.stored || (how == Raw && p.stored < decoded) || (how == GpuDeflate && p.stored < 7) || (how == GpuLzw && p.stored < 2) ||
               (how == GpuLzw && decoded > 0xFFFE0000ull)) how = Host;
            // (a compressed strip claiming more stored bytes than any encoder makes of it: decoded on the host, as libtiff
            // decodes it, so that the claim, which a damaged byte count can make up to the file's size, sizes no part or
            // staging; a valid strip is at most 1.5 times its size and a few bytes: LZW's 12-bit codes of a byte each,
            // zstd's raw blocks (ZSTD_compressBound: 1/256 more and 64 bytes), deflate's stored blocks and fixed codes of
            // 9 bits (1/8 more). Of a slice's short last strip, which may be stored with all its rows, the whole strip's size)
            if((how == GpuZstd || how == GpuDeflate || how == GpuLzw) && p.stored > 2*whole + ((uint64_t)64 << 10)) how = Host;
            if(how == Raw) p.stored = decoded;
            // (stored bytes that are not all in the file, as a damaged or crafted byte count or offset claims: the read
            // goes to the CPU reader, which reports it, before any staging is sized for them)
            if(p.stored && (p.at > fileSize || p.stored > fileSize - p.at)){ bad = 1; break; }
            const bool gpu = how != Host;
            p.u = unitFor(out, (uint64_t)k, row0, col0, rows, cols, pitch, x, y, spp, planar ? (uint16_t)plane : (uint16_t)0xFFFF,
                          es, gpu && byteSwapped, gpu ? pred : PREDICTOR_NONE);
            p.how = how;
            p.decoded = how == GpuZstd || how == GpuDeflate ? whole : decoded;
            p.least = decoded;
            p.read = ri;
            p.dir = dir;
            p.strile = (uint32_t)i;
            p.tiled = tiled;
            list.push_back(p);
        }
    }
    }
    if(bad) return false;
    // (all at once: grown by doubling, the list of a stack of small strips touches as many new pages again)
    size_t all = units.size();
    for(const auto &l : per) all += l.size();
    if(all > units.capacity()) units.reserve(std::max(all, 2*units.capacity()));
    for(auto &l : per) units.insert(units.end(), l.begin(), l.end());
    return true;
}

// A part of the units: those that go to the GPU together, and where their tables are in its staging
struct Part {
    size_t begin = 0, end = 0;
    uint64_t staging = 0, decoded = 0;
    uint64_t behind = 0;                              // (the room between its last strip and the end mark that comes on top of endGap, for a part planned by the count: see tempAsk)
    uint64_t endMark = 0;                             // (for the check of nvCOMP's output; 0: none)
    bool roomy = false;                               // (decoded into a buffer with room around it, see roomAround)
    uint64_t unitsAt = 0, listAt = 0, arraysAt = 0;   // (offsets in the staging: the unit table, the predictor list, nvCOMP's arrays)
    uint32_t nGpu[NKinds] = {0, 0, 0}, nList = 0;
    uint32_t nFill = 0;                               // (the small frames of our own beside its zstd strips, not counted in nGpu or total: see fillFrame)
    uint64_t fillAt = 0;                              // (and the one frame that all of them point to, in the staging)
    uint64_t maxChunk[NKinds] = {0, 0, 0}, total[NKinds] = {0, 0, 0};
    uint32_t esCount[4] = {0, 0, 0, 0};               // (units of 1-, 2-, 4- and 8-byte elements, in that order in the table)
    uint32_t maxRows[4] = {0, 0, 0, 0}, maxTiles[4] = {0, 0, 0, 0};
    uint64_t cutRoom = 0, cutOver = 0;                // (the zstd strips with more room than the image's rows take, see Planned: their room, and what of it is more)
    size_t tempNeed[NCodecs] = {0, 0};                // (nvCOMP's temporary memory for all its streams, when partFits asked)
    bool tempAsked[NCodecs] = {false, false};
    size_t tempNamed = 0;                             // (what nvCOMP itself names for its zstd streams, where the part is planned by the count; else 0)
    LentPart lent;                                    // (its GPU buffers laid out in lent memory: its front and the rest)
    uint64_t lentNeed = 0;                            // (and the bytes of both: see GpuTiffScratch)
    // (what nvCOMP is given of a codec, and asked its temporary memory by: the strips, and the small frames beside zstd's)
    uint32_t streams(int codec) const { return nGpu[codec] + (codec == Zstd ? nFill : 0); }
    uint64_t bytes(int codec) const;
};

// The room in front of part p's decoded strips: its zstd strips are the first in the buffer
uint64_t frontOf(const Part &p){ return p.nGpu[Zstd] ? frontGap(p.maxChunk[Zstd]) : 0; }
// Where the end mark of part p goes in its buffers v, counted from the start of the buffer of the decoded strips: at the end of a buffer of the library's own,
// which may be bigger than the part; in lent memory where layOut has it, since the part's other buffers follow (the same place by
// either formula, since a part's buffers there are as big as asked, to the byte)
uint64_t endOf(const Part &p, const PartBufs &v){ return v.from == 1 ? p.endMark : v.b[1]/16*16 - markBytes; }

int esIndex(uint64_t es){ return es == 1 ? 0 : es == 2 ? 1 : es == 4 ? 2 : 3; }

// Small frames of our own, decoded beside the zstd strips of a part whose short last strips the host decodes (Planned::was): nvCOMP takes 0.7 to 4.5 ms a call less
// for a part's 4 to 200 big strips with small ones among them than without, the most for few, which made such a read slower than one that left it the short ones. A part of
// 128 strips, ms without, with the slices' own short ones, and with these: RTX 6000 Ada 19.0, 18.3, 18.0; B200 28.1, 26.9, 26.7; TITAN V 37.5, 36.2, 35.6. As many as
// there were short strips do as well as those, 256 a little better, 1,024 no better. Each one is 16 bytes in one block that repeats a byte; all point to one copy in the part's
// staging, and each has fillRoom bytes of its own after the statuses, with a mark after its bytes as a strip has: to nvCOMP and to the check of its output they
// are strips like the others, which no unit places. (For tests, CPPTIFF_GPU_TEST_FAIL=fillers:<n>: so many)
const uint8_t fillFrame[] = {0x28, 0xB5, 0x2F, 0xFD, 0x20, 16, (16 << 3) | (1 << 1) | 1, 0, 0, 0};
const uint64_t fillBytes = 16, fillRoom = fillBytes + markBytes;
uint32_t fillFrames(const bool tails, const uint64_t strips){ return tails && strips ? (uint32_t)testHookNumber("fillers", 256) : 0; }
uint64_t Part::bytes(int codec) const { return total[codec] + (codec == Zstd ? nFill*fillBytes : 0); }
// (to part p, whose staging is laid out but for them: tails: the host has short last zstd strips of it. Their places in nvCOMP's arrays, which are the last thing there, and the frame)
void addFillers(Part &p, const bool tails){
    p.nFill = fillFrames(tails, p.nGpu[Zstd]);
    if(!p.nFill) return;
    p.fillAt = p.staging + 5*8*(uint64_t)p.nFill;
    p.staging = p.fillAt + alignUp(sizeof fillFrame, 64);
}
// What part p needs of a slot's buffer for the check: what it found, each stream's bytes and status, and the small frames' rooms
uint64_t workNeed(const uint64_t streams, const uint64_t fill){ return 64 + alignUp(streams*8, 64) + alignUp(streams*4, 64) + fill*fillRoom; }
uint64_t workNeed(const Part &p){ return workNeed((uint64_t)p.streams(Zstd) + p.nGpu[Deflate] + p.nGpu[LzwKind], p.nFill); }

// Lays out part p's staging: the GPU codecs' stored bytes (zstd's, then deflate's, aligned as nvCOMP asks; a
// deflate stream's data starts two bytes in, after its zlib header), the other units' bytes, then the tables;
// and nvCOMP's outputs in the decode buffer. packed: the other units with no gap between those of elements of one size, so that
// strips that follow each other in the output do in the staging too, see joinedCopies. p is new, laid out once: it adds to p's counts, and p.decoded
// is without the room of p.behind, which comes later
void layOut(std::vector<Planned> &units, Part &p, const Ctx &c, const bool packed){
    // (only the passes that find something: most files' strips are all of one kind)
    bool has[4] = {false, false, false, false}, tails = false;
    uint64_t most = 0;   // (its biggest zstd strip)
    for(size_t i = p.begin; i < p.end; i++){
        const auto how = units[i].how;
        tails = tails || units[i].was == GpuZstd;
        has[how == GpuZstd ? 0 : how == GpuDeflate ? 1 : how == GpuLzw ? 2 : 3] = true;
        if(how == GpuZstd) most = std::max(most, units[i].decoded);
    }
    // (see frontOf)
    uint64_t off = 0, dec = has[0] ? frontGap(most) : 0;
    for(int pass = 0; pass < 4; pass++)
        if(has[pass]) for(size_t i = p.begin; i < p.end; i++){
            Planned &q = units[i];
            const int codec = q.how == GpuZstd ? Zstd : q.how == GpuDeflate ? Deflate : q.how == GpuLzw ? LzwKind : -1;
            if(pass == 0 && codec == Zstd){
                off = alignUp(off, std::max<uint64_t>(c.align[Zstd].input, 8));
                q.stage = off;
                off += q.stored;
            }
            else if(pass == 1 && codec == Deflate){
                off = alignUp(off + 2, std::max<uint64_t>(c.align[Deflate].input, 8)) - 2;
                q.stage = off;
                off += q.stored;
            }
            else if(pass == 2 && codec == LzwKind){
                off = alignUp(off, 8);
                q.stage = off;
                off += q.stored;
            }
            else if(pass == 3 && codec < 0){
                off = alignUp(off, packed ? std::max<uint64_t>(q.u.es, 1) : 16);
                q.stage = off;
                off += q.decoded;
            }
            else continue;
            if(codec >= 0){
                dec = alignUp(dec, codec == LzwKind ? 16 : std::max<uint64_t>(c.align[codec].output, 16));
                q.decOff = dec;
                dec += q.decoded + (codec == LzwKind ? 0 : markBytes);
                p.nGpu[codec]++;
                p.maxChunk[codec] = std::max(p.maxChunk[codec], q.decoded);
                p.total[codec] += q.decoded;
                if(codec == Zstd && q.least < q.decoded){ p.cutRoom += q.decoded; p.cutOver += q.decoded - q.least; }
            }
        }
    uint32_t nAll = 0;
    for(size_t i = p.begin; i < p.end; i++){
        const Planned &q = units[i];
        p.esCount[esIndex(q.u.es)]++;
        if(q.u.predictor == PREDICTOR_HORIZONTAL) p.nList++;
        const int e = esIndex(q.u.es);
        p.maxRows[e] = std::max(p.maxRows[e], q.u.rows);
        const uint32_t spp = q.u.plane == 0xFFFF ? q.u.samples : 1;
        const uint64_t tiles = (uint64_t)((q.u.cols + 31)/32)*((q.u.rows + 31)/32)*spp;
        p.maxTiles[e] = (uint32_t)std::min<uint64_t>(std::max<uint64_t>(p.maxTiles[e], tiles), 0xFFFFFFFFu);
        nAll++;
    }
    off = alignUp(off, 64);
    p.unitsAt = off;
    off += (uint64_t)nAll*sizeof(Unit);
    p.listAt = off;
    off += alignUp((uint64_t)p.nList*4, 64);
    p.arraysAt = off;
    // nvCOMP's arrays, zstd's streams then deflate's, then the LZW kernel's: input pointers, input sizes, output
    // sizes, output pointers, and the bytes of the image's rows
    off += 5*8*(uint64_t)(p.nGpu[Zstd] + p.nGpu[Deflate] + p.nGpu[LzwKind]);
    p.staging = off;
    addFillers(p, tails);
    // (for the check of nvCOMP's output. Never less room than endGap, in the smallest part too: one that has no room for it does not go to the GPU)
    p.endMark = p.nGpu[Zstd] + p.nGpu[Deflate] ? alignUp(dec, 16) + endGap : 0;
    if(p.endMark) dec = p.endMark + markBytes;
    p.decoded = dec;
}

// What one strip adds to the sizes of a part, as layOut counts them
// (least: see Planned)
struct Weight { uint64_t stored = 0, decoded = 0, least = 0; int kind = -1; bool listed = false, tail = false; };
// The sizes that layOut gives a part of the strips from begin to end, without a place written: staging, decoded and what nvCOMP is asked by. For a
// plan that is only tried: one pass over a few bytes a strip, where layOut goes over the strips themselves five times (0.6 to 0.9 ms for 32,768)
Part sized(const std::vector<Weight> &w, const size_t begin, const size_t end, const Ctx &c){
    Part p;
    p.begin = begin;
    p.end = end;
    // (each kind's bytes from the aligned place where its first starts: the kinds follow each other as layOut's passes do)
    uint64_t in[4] = {0, 0, 0, 0}, out[NKinds] = {0, 0, 0}, alignIn[4], alignOut[NKinds];
    for(int k = 0; k < NCodecs; k++){ alignIn[k] = std::max<uint64_t>(c.align[k].input, 8); alignOut[k] = std::max<uint64_t>(c.align[k].output, 16); }
    alignIn[LzwKind] = 8;
    alignOut[LzwKind] = alignIn[3] = 16;
    bool tails = false;
    for(size_t i = begin; i < end; i++){
        const Weight &x = w[i];
        p.nList += x.listed;
        tails = tails || x.tail;
        if(x.kind < 0){
            in[3] = alignUp(in[3], alignIn[3]) + x.decoded;
            continue;
        }
        in[x.kind] = alignUp(in[x.kind], alignIn[x.kind]) + x.stored;
        out[x.kind] = alignUp(out[x.kind], alignOut[x.kind]) + x.decoded + (x.kind == LzwKind ? 0 : markBytes);
        p.nGpu[x.kind]++;
        p.maxChunk[x.kind] = std::max(p.maxChunk[x.kind], x.decoded);
        p.total[x.kind] += x.decoded;
        if(x.kind == Zstd && x.least < x.decoded){ p.cutRoom += x.decoded; p.cutOver += x.decoded - x.least; }
    }
    uint64_t off = 0, dec = frontOf(p);
    for(const int k : {(int)Zstd, (int)Deflate, (int)LzwKind, 3}) if(in[k]) off = (k == Deflate ? alignUp(off + 2, alignIn[k]) - 2 : alignUp(off, alignIn[k])) + in[k];
    for(const int k : {(int)Zstd, (int)Deflate, (int)LzwKind}) if(p.nGpu[k]) dec = alignUp(dec, alignOut[k]) + out[k];
    const uint64_t gpu = (uint64_t)p.nGpu[Zstd] + p.nGpu[Deflate] + p.nGpu[LzwKind];
    p.staging = alignUp(off, 64) + (uint64_t)(end - begin)*sizeof(Unit) + alignUp((uint64_t)p.nList*4, 64) + 5*8*gpu;
    addFillers(p, tails);
    p.endMark = p.nGpu[Zstd] + p.nGpu[Deflate] ? alignUp(dec, 16) + endGap : 0;
    p.decoded = p.endMark ? p.endMark + markBytes : dec;
    return p;
}

// Whether u is whole rows of a row-major output with all of each pixel's samples: a strip, or a tile as wide as the image, not of
// one of several planes
bool wholeRows(const Unit &u){
    const uint64_t spp = u.plane == 0xFFFF ? u.samples : 1;
    return spp == u.samples && !u.col0 && u.cols == u.x && u.pitch == (uint64_t)u.x*spp;
}
// Whether unit q, once read or decoded by the CPU, only has to be copied to such an output: whole rows in the machine's byte order
// (libtiff leaves them so, and strips stored as they are may be in it)
bool onlyCopied(const Planned &q){
    return wholeRows(q.u) && !(q.how == Raw && ((q.u.swap && q.u.es > 1) || q.u.predictor != PREDICTOR_NONE));
}

// The copies that place the units of part p, all of them read or decoded by the CPU into its staging, in a row-major output as they
// are, so that no kernel has to (see onlyCopied), joined where both their staging and their output go on. Those of one read alone: the
// outputs of two may touch and be an allocation each, and the driver refuses a copy that spans two. False where a unit is to be moved
// about, or where the copies would be small ones (under 64 KiB on average), of which a call each costs more than one launch for all
struct Placed { uint64_t to, from, bytes; };
bool joinedCopies(const std::vector<Planned> &units, const Part &p, const std::vector<ReadState> &rs, std::vector<Placed> &copies){
    copies.clear();
    uint64_t all = 0;
    size_t of = 0;
    for(size_t i = p.begin; i < p.end; i++){
        const Planned &q = units[i];
        const Unit &u = q.u;
        if(rs[q.read].cpu) continue;
        if((q.how != Raw && q.how != Host) || (u.swap && u.es > 1) || u.predictor != PREDICTOR_NONE || !wholeRows(u)) return false;
        const uint64_t row = (uint64_t)u.pitch*u.es, to = u.out + ((uint64_t)u.slice*u.y + u.row0)*row, bytes = u.rows*row;
        all += bytes;
        if(!copies.empty() && of == q.read && copies.back().to + copies.back().bytes == to && copies.back().from + copies.back().bytes == q.stage)
            copies.back().bytes += bytes;
        else copies.push_back({to, q.stage, bytes});
        of = q.read;
    }
    return copies.size() <= 1 || all/copies.size() >= ((uint64_t)64 << 10);
}

// Whether part p (laid out) fits the buffers slot sl holds, so that the parts loop grows none of them: its conditions
// one for one, with every GPU-decoded unit of the part counted (before the loop no read has gone to the CPU, which can
// only make a part need less). nvCOMP's temporary size is asked as the loop asks it (on sl's stream), unless p has it, and kept in p for
// the loop; a size it cannot give counts as not fitting (the loop asks again and reports it).
bool partFits(const Api* a, Part &p, const Slot &sl){
    if(p.staging > sl.compBytes || std::max<uint64_t>(p.decoded, 16) > sl.decBytes) return false;
    if(workNeed(p) > sl.workBytes) return false;
    for(int codec = 0; codec < NCodecs; codec++){
        if(!p.nGpu[codec]) continue;
        NvcompOpts o{};
        size_t temp = p.tempNeed[codec];
        if(!p.tempAsked[codec] && a->tempSize6[codec]) queuedBeside(sl.stream);
        const int tr = p.tempAsked[codec] ? 0
                     : a->tempSize6[codec] ? a->tempSize6[codec](p.streams(codec), p.maxChunk[codec], o, &temp, p.bytes(codec), sl.stream)
                     : a->tempSize5[codec] ? a->tempSize5[codec](p.streams(codec), p.maxChunk[codec], o, &temp, p.bytes(codec)) : -1;
        if(tr) return false;
        p.tempNeed[codec] = temp;
        p.tempAsked[codec] = true;
        if(std::max<size_t>(temp, 16) > sl.tempBytes) return false;
    }
    return true;
}

// nvCOMP's temporary memory in slot from and the buffer of the decoded strips in slot to change places: a read without zstd and deflate strips on the GPU
// has no use for the first, and one of deflate strips for a few MiB of it, where zstd reads leave it three times as big as what they decode. Nothing is
// made or let go of; again, and all is as it was. Both slots are the read's own, and it is under the lock, so that another call that counts the buffers
// (heldBytes) counts each once
void tempForDecoded(Ctx &c, Slot &from, Slot &to){
    std::lock_guard<std::mutex> g(c.m);
    std::swap(from.temp, to.dec);
    std::swap(from.tempBytes, to.decBytes);
}

double secondsSince(std::chrono::steady_clock::time_point t0){
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// n bytes at byte at of tif's file read into buf
bool readAt(TIFF* tif, const uint64_t at, uint8_t* buf, const size_t n){
#ifdef __linux__
    return pread(TIFFFileno(tif), buf, n, (off_t)at) == (ssize_t)n;
#else
    thandle_t h = TIFFClientdata(tif);
    return TIFFGetSeekProc(tif)(h, (toff_t)at, SEEK_SET) == (toff_t)at && (size_t)TIFFGetReadProc(tif)(h, buf, (tmsize_t)n) == n;
#endif
}
// Whether the page of tif's file that holds byte at is not in the page cache, or cannot be asked for. (Linux says of a file that the caller may
// not write that it is there: the times of the reads tell then)
bool pageCold(TIFF* tif, const uint64_t at){
#ifdef __linux__
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    void* const p = mmap(nullptr, (size_t)page, PROT_READ, MAP_SHARED, TIFFFileno(tif), (off_t)(at/page*page));
    if(p == MAP_FAILED) return true;
    unsigned char there = 0;
    const bool cold = mincore(p, (size_t)page, &there) != 0 || !(there & 1);
    munmap(p, (size_t)page);
    return cold;
#else
    (void)tif; (void)at;
    return false;
#endif
}

// The size that a zstd frame says it decodes to, by its first n bytes (16, or all there are); most where it says none
uint64_t frameSays(const uint8_t* p, const size_t n, const uint64_t most){
    if(n < 6) return most;
    const unsigned flag = p[4] >> 6, single = (p[4] >> 5) & 1, bytes = flag ? 1u << flag : single, at = single ? 5 : 6;
    if(!bytes || at + bytes > n) return most;
    uint64_t size = bytes == 2 ? 256 : 0;
    for(unsigned k = 0; k < bytes; k++) size += (uint64_t)p[at + k] << (8*k);
    return size;
}

// A zstd strip that a read short of GPU memory looked at (zstdNeedPerByte): its place among the strips looked for, its bytes, and what it takes of
// nvCOMP's temporary memory
struct Sampled { uint32_t place; uint64_t stored, room, need; };

// What the zstd strips of units take of nvCOMP's temporary memory for each byte of their room (roomOf), estimated from up to 16 of them, spread evenly, by
// their frames' headers alone; 0: no estimate. nvCOMP names about 3 bytes whatever the strips hold; those of a camera at zstd's level 1 take 1.0 to
// 1.2, at levels 3 and 9 about 2. The dearest four neighbours count, and a tenth more: of 84 stacks put together from two contents (dark ends, a dense
// last quarter, a tenth of it dense) the dearest part of 64 MiB then goes in one call of nvCOMP in 67, with their mean and a quarter more in 32. Only
// parts are planned by it: nvCOMP is given what the strips of a call were counted to take.
// By the calling thread, in 0.01 to 0.10 ms where the file is in the page cache. Of a cold file, where each small read would wait for the storage: no
// estimate. In the order 0, 2 ... 14, 1, 3 ... 15, since it ends after 8 strips once 48 small reads are done, which would leave the read's second half
// out. Of a batch, 4 files at most, spread evenly: a file can have to be opened for it
// Where slices' short last strips have a whole one's room (cut), which they take next to nothing for unless they are stored with all the rows, half of the
// places are among those, and they have an estimate of their own
struct NeedPerByte {
    double whole = 0, cut = 0;
    // (all, cutRoom: the room of all the strips, and of those)
    double of(const uint64_t all, const uint64_t cutRoom) const { return whole*(double)(all - cutRoom) + cut*(double)cutRoom; }
};
const uint32_t samplesMost = 16;
void addWork(cpptiff_forecast::Work &to, const cpptiff_forecast::Work &w){
    uint64_t cpptiff_forecast::Work::* const sums[] = {&cpptiff_forecast::Work::frames, &cpptiff_forecast::Work::stored, &cpptiff_forecast::Work::decoded, &cpptiff_forecast::Work::blocks,
        &cpptiff_forecast::Work::sequenceBlocks, &cpptiff_forecast::Work::literalBlocks, &cpptiff_forecast::Work::copied, &cpptiff_forecast::Work::filled,
        &cpptiff_forecast::Work::literals, &cpptiff_forecast::Work::sequences};
    uint64_t cpptiff_forecast::Work::* const most[] = {&cpptiff_forecast::Work::mostLiterals, &cpptiff_forecast::Work::mostSequences, &cpptiff_forecast::Work::mostCopied,
        &cpptiff_forecast::Work::mostDecoded, &cpptiff_forecast::Work::mostBlocks};
    for(const auto m : sums) to.*m += w.*m;
    for(const auto m : most) to.*m = std::max(to.*m, w.*m);
    to.known = to.known && w.known;
}
// (seen: what those looked at hold, together, for the forecast, also with a version of 0, which has no estimate; left as it is where a file is cold or a
// strip not understood)
double zstdNeedOf(const std::vector<Planned> &units, const uint64_t nZstd, const size_t nReads, const uint32_t version, Handles &hs, const int cut, const uint32_t most, double &took, int &reads,
                  cpptiff_forecast::Work &seen){
    const uint32_t filesMost = 4;
    std::vector<Sampled> taken;
    cpptiff_forecast::Work all;
    // (for tests, CPPTIFF_GPU_TEST_FAIL=countcold:0: every file cold; :1: none, whatever its reads take; :2: the slices' short last strips)
    if(!nZstd || testHook("countcold", 0) || (cut == 1 && testHook("countcold", 2))) return 0;
    const bool warm = testHook("countcold", 1);
    // (of: the units to choose from, where they are not all of them; cut: 1 those with more room than their rows take, 0 the others, -1 all)
    std::vector<size_t> of;
    if(nZstd != units.size() || nReads > filesMost || cut >= 0){
        std::vector<uint32_t> files;
        for(const Planned &q : units) if(q.how == GpuZstd && (files.empty() || files.back() != q.read)) files.push_back(q.read);
        if(files.size() > filesMost){
            std::vector<uint32_t> some;
            for(uint32_t j = 0; j < filesMost; j++) some.push_back(files[(2*j + 1)*files.size()/(2*filesMost)]);
            files.swap(some);
        }
        for(size_t i = 0, f = 0; i < units.size(); i++){
            while(f < files.size() && files[f] < units[i].read) f++;
            if(f < files.size() && files[f] == units[i].read && units[i].how == GpuZstd && (cut < 0 || (units[i].least < units[i].decoded) == (cut == 1))) of.push_back(i);
        }
        if(of.empty()) return 0;
    }
    const uint64_t n = of.empty() ? units.size() : of.size();
    const uint32_t places = (uint32_t)std::min<uint64_t>(most, n);
    const int before = reads;
    bool cold = false;
    for(uint32_t k = 0; k < places; k++){
        const uint32_t place = 2*k < places ? 2*k : 2*(k - (places + 1)/2) + 1;
        const uint64_t i = (2*(uint64_t)place + 1)*n/(2*places);
        const Planned &q = units[of.empty() ? (size_t)i : of[(size_t)i]];
        TIFF* const tif = hs.get(0, q.read);
        if(!tif || (!k && !warm && pageCold(tif, q.at))) return 0;
        auto look = [&](const uint64_t from, const size_t bytes, uint8_t* buf) -> const uint8_t* {
            const auto t0 = std::chrono::steady_clock::now();
            if(cold || !readAt(tif, q.at + from, buf, bytes)) return nullptr;
            const double t = secondsSince(t0);
            took += t;
            cold = !warm && ((!reads && t > 0.1e-3) || took > 0.3e-3);
            reads++;
            return buf;
        };
        // (its first bytes, which say what it decodes to, and once more for the count from here)
        uint8_t head[16];
        const size_t nHead = (size_t)std::min<uint64_t>(q.stored, sizeof head);
        if(!look(0, nHead, head)) return 0;
        const uint64_t says = frameSays(head, nHead, roomOf(q));
        cpptiff_forecast::Work w;
        const bool known = says >= wantedOf(q) && says <= roomOf(q) &&
                           cpptiff_forecast::addFrameAt(w, [&](const uint64_t from, const size_t bytes, uint8_t* buf){ return !from && bytes <= nHead ? head : look(from, bytes, buf); },
                                                        q.stored, says);
        const uint64_t need = known ? cpptiff_forecast::workBytes(w, version, 0) : 0;
        if(cold || !known || (version && !need)) return 0;
        taken.push_back({place, q.stored, roomOf(q), need});
        addWork(all, w);
        if(taken.size() >= most/2 && reads - before >= (int)(3*most)) break;
    }
    std::sort(taken.begin(), taken.end(), [](const Sampled &x, const Sampled &y){ return x.place < y.place; });
    const size_t beside = taken.size() < samplesMost/2 ? 1 : 4;
    double dearest = 0;
    for(size_t i = 0; i + beside <= taken.size(); i++){
        double need = 0, room = 0;
        for(size_t j = i; j < i + beside; j++){ need += (double)taken[j].need; room += (double)taken[j].room; }
        dearest = std::max(dearest, need/std::max(room, 1.0));
    }
    seen = all;
    return 1.1*dearest;
}
bool zstdNeedPerByte(const std::vector<Planned> &units, const uint64_t nZstd, const size_t nReads, const uint32_t version, Handles &hs, const bool anyCut, NeedPerByte &need,
                     cpptiff_forecast::Work &seen){
    seen = cpptiff_forecast::Work();
    cpptiff_forecast::Work ofCut;
    double took = 0;
    int reads = 0;
    need.whole = zstdNeedOf(units, nZstd, nReads, version, hs, anyCut ? 0 : -1, anyCut ? samplesMost/2 : samplesMost, took, reads, seen);
    if(need.whole > 0 && anyCut) need.cut = zstdNeedOf(units, nZstd, nReads, version, hs, 1, samplesMost/2, took, reads, ofCut);
    // (the short strips cold, or not understood: so is the file)
    if(need.whole > 0 && anyCut && !(need.cut > 0)) seen = cpptiff_forecast::Work();
    return need.whole > 0 && (!anyCut || need.cut > 0);
}
// The temporary memory given to nvCOMP for zstd strips counted to take so much together
uint64_t countGiven(const uint64_t counted){ return alignUp(counted + 64, 4096); }

}  // namespace

CPPTIFF_API bool gpuReadTiffAvailable(std::string &why){
    const Api* a = api(&why);
    if(!a) return false;
    const CaptureRelaxed relaxed(a);
    CUdevice dev = 0;
    if(a->cuDeviceGet(&dev, 0)){
        why = "no NVIDIA GPU was found";
        return false;
    }
    // (a GPU of compute capability 7.0 or newer among those CUDA shows the process: the kernels are PTX for 7.0)
    int count = 1, oldest = 0;
    if(a->cuDeviceGetCount && a->cuDeviceGetCount(&count)) count = 1;
    for(int i = 0; i < count; i++){
        if(a->cuDeviceGet(&dev, i)) continue;
        const int cc = computeCapability(a, dev);
        if(cc == 0 || cc >= 70) return true;
        oldest = oldest ? std::min(oldest, cc) : cc;
    }
    why = oldGpuText(oldest);
    return false;
}

CPPTIFF_API int gpuTiffSetAsideOn(const int device){
    // (nothing set aside or marked anywhere: two atomic loads, no driver call; in a child made by fork() after its
    // parent loaded the driver, nothing either, see nothingSetAside)
    if(nothingSetAside()) return 0;
    // (its driver calls with the thread's capture mode relaxed first, so that a CUDA graph capture in another thread
    // stays valid: see setAsideOn)
    try{ return setAsideOn(apiLoadedHere(), device); }
    catch(...){ return -1; }
}

CPPTIFF_API int gpuTiffNothingSetAside(){ return nothingSetAside() ? 1 : 0; }

CPPTIFF_API void gpuTiffGaveBack(const int device){
    // (nothing where the driver is not loaded, nor in a child made by fork() after its parent loaded it, as above)
    if(apiLoadedHere()) nvGaveBackOn(device);
}


CPPTIFF_API bool gpuTiffNvcompVersion(std::string &version, std::string &why){
    return gpuTiffNvcompVersion(version, why, true);
}

CPPTIFF_API bool gpuTiffNvcompVersion(std::string &version, std::string &why, bool load){
    version.clear();
    why.clear();
    if(!load){
        // (what the process's reads and writes found, loading nothing)
        const Api* a = apiIfLoaded();
        if(!a || nvcompNoted(&why)) return false;
        if(!nvcompLoaded()) return false;
        version = a->nvcompVersion;
        return true;
    }
    const Api* a = api(&why);
    if(!a) return false;
    const CaptureRelaxed relaxed(a);
    if(!nvcomp(a, &why)) return false;
    // (and that it runs on device 0, CUDA's first device of those the process sees)
    CUdevice dev = 0;
    if(!a->cuDeviceGet(&dev, 0) && !nvcompRunsOn(a, computeCapability(a, dev), why)) return false;
    version = a->nvcompVersion;
    return true;
}

CPPTIFF_API void gpuReadTiffSetNvcompLibrary(const std::string &path){
    setNvcompLibrary(path);
}

CPPTIFF_API void gpuReleaseTiffBuffers(){
    // (no GPU read or write has loaded the driver: nothing was kept)
    if(const Api* a = apiIfLoaded()){
        // (its frees and stream queries with the thread's capture mode relaxed: see CaptureRelaxed)
        const CaptureRelaxed relaxed(a);
        releaseBuffers(a);
    }
}

// (these two take no lock once the driver is loaded: Python calls them with its GIL held, and api()'s lock is held for as
// long as another thread's read loads nvCOMP)
CPPTIFF_API int gpuTiffRelaxCaptureMode(){
    const Api* a = apiLoadedHere();
    if(!a) a = api(nullptr);
    if(!a || !a->cuThreadExchangeStreamCaptureMode) return -1;
    int mode = 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */;
    return a->cuThreadExchangeStreamCaptureMode(&mode) ? -1 : mode;
}

CPPTIFF_API void gpuTiffRestoreCaptureMode(const int mode){
    const Api* a = mode >= 0 ? apiLoadedHere() : nullptr;
    if(!a || !a->cuThreadExchangeStreamCaptureMode) return;
    int m = mode;
    a->cuThreadExchangeStreamCaptureMode(&m);
}

CPPTIFF_API uint8_t gpuReadTiff(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threadsGiven,
                    std::string &errString){
    return gpuReadTiff(reads, flipXY, stream, threadsGiven, errString, nullptr);
}

// What a read that told its caller it is short (GpuTiffScratch's point 13) leaves for the caller's next one on the same thread and into the
// same output, which is that read made after all. planB, freeB: the free memory it planned its parts for, and what it found once the buffers
// that the library itself kept had gone, for one with no scratch, which finds those gone. The pinned buffers made
// before it told so can have cost 2 MiB of the GPU's: planned with what is free after that, a read whose smallest part had just had room
// went by the CPU, and pinned 90 MB more than the one read that CPPTIFF_GPU_LEND=0 makes, which decides before it pins. decodes, keep:
// whether the CPU decodes strips of it where nothing is lent, and the hostKeep it has then, for one in a block, which lets go of the same
// pinned buffers as it ends
namespace { struct ToldShort { const Ctx* c; const void* out; uint64_t planB, freeB, keep; bool decodes; }; }
static thread_local ToldShort toldShort = {nullptr, nullptr, 0, 0, 0, false};

namespace {
// What only the thread that called gpuReadTiff can say, noted there once, before anything else, and handed on with the call: in a child made
// by fork() the read runs on another thread. context: noted for a read with a lender. outBytes: the outputs' sizes, where the caller gave them
struct Caller { CallerFacts facts; uint64_t thread = 0; std::chrono::steady_clock::time_point start; const std::vector<uint64_t>* outBytes = nullptr; };
// What readRun says of a call once, as it ends, whatever became of it: with CPPTIFF_GPU_PROFILE on stderr (printLine), and to its lender. Whether
// the read was short of GPU memory (asked: whether that was looked at; wants: what its parts would take by the size nvCOMP names, countWants: by the
// count of its strips where they were planned by that, and what was free), whether it had GPU work queued in memory lent to it (borrowed), the parts
// of its own plan, those whose GPU work was begun, and those sent whole (batches). handed: the whole call went to another thread, whose readRun says it.
// again: it failed in memory lent to it, and what this says is of its second run. lateMs, lateNot: nvCOMP started at its end for later reads, how long that took, or why it was not
struct ReadLine {
    bool asked = false, isShort = false, counted = false, borrowed = false, again = false, handed = false;
    uint64_t wants = 0, countWants = 0, freeB = 0, ownParts = 0, begun = 0, batches = 0;
    double lateMs = 0;
    const char* lateNot = nullptr;
};
}
static uint8_t readRun(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threadsGiven,
                       std::string &errString, GpuTiffScratch* scratch, const Caller &caller);
namespace {
// What outlives a run of a read's body, in this order: made in it, by it, and gone only once a block lent to it is back. inFlight: the call is
// under way; relaxed: the thread's capture mode; after: the frees that had to wait for the block
struct RunKeeps { Late<CallInFlight> inFlight; Late<CaptureRelaxed> relaxed; AfterBack after; };
}

// (the read itself; readRun, below, marks its context "cannot tell" where it must, see CallMark)
static uint8_t readBody(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threadsGiven,
                        std::string &errString, GpuTiffScratch* scratch, CallMark &mk, const Caller &caller, ReadLine &line, Lending &lending, RunKeeps &keeps){
    // (in a child made by fork(), on the thread that forked: the host's parallel regions, of threads threads, run
    // on the child's thread for parallel regions, see forksafety.h; a failure to start that thread is the call's)
    if(cpptiff_fork::needRegionThreadFor(threadsGiven > 0 ? threadsGiven : std::max(1, omp_get_max_threads()))){
        uint8_t r = 1;
        // (whether the call on the child's thread began: an exception out of it, which it does not throw, may have left
        // GPU work queued, and its error then says so, as gpuReadTiff's own errors do)
        bool began = false;
        try{
            void* const s = streamForHandOff(stream, "read");
            std::string why;
            // (with the facts noted on the thread that called: this one's CUDA context and number are not the program's)
            if(!cpptiff_fork::onRegionThread([&]{ began = line.handed = true; r = readRun(reads, flipXY, s, threadsGiven, errString, scratch, caller); }, &why)){
                errString = "GPU read: "+why;
                return 1;
            }
        }
        catch(const std::exception &e){
            if(began){
                // (the call on the child's thread marked its own context as it ended, where it had to)
                errString = gpuText(std::string("could not confirm that the GPU finished this read (")+e.what()+"); its work may still write into out");
                return 1;
            }
            // (a failure of the GPU path, as CUDA unusable in this child, keeps CPPTIFF_GPU_ERROR_PREFIX in front)
            std::string m = e.what();
            const bool gpu = isGpuText(m);
            if(gpu) m.erase(0, std::strlen(CPPTIFF_GPU_ERROR_PREFIX));
            errString = "GPU read: "+m;
            if(gpu) errString = gpuText(errString);
            return 1;
        }
        CPPTIFF_RETHROW_FORCED_UNWIND
        catch(...){
            errString = began ? gpuText("could not confirm that the GPU finished this read; its work may still write into out")
                              : std::string("GPU read: an unknown exception");
            return 1;
        }
        return r;
    }
    TIFFSetWarningHandler(DummyHandler);
    errString.clear();
    if(reads.empty()) return 0;
    // (for tests: what the caller's thread noted, whatever thread this is)
    if(testHook("callerfacts", 0)){
        errString = "the caller's context "+std::to_string((unsigned long long)(uintptr_t)caller.facts.context)+", thread "+std::to_string(caller.thread);
        return 1;
    }
    // (a caller that only asks to be told where the read is short: a read with no scratch from here on, see GpuTiffScratch's
    // point 13; so too where the library's switch says that nothing is told, and with a lender that is not to be asked always or that
    // this library cannot ask, point 15:
    // with a scratch that has no block it would go as one of CPPTIFF_GPU_LEND=1's, keep no buffers, never go through pinned memory
    // and could fail where the read with no scratch works)
    const bool block = scratch && scratch->base && scratch->bytes;
    // (one that may ask its lender itself, in the middle of the call: see askToLend. Not one made from inside a lender: it must wait for nobody)
    const int lends = borrowSwitch();
    if((lends == BorrowAlways || lends == BorrowForecast) && !lending.second && !block && lenderOf(scratch) && !insideQuestion()){
        lending.who = scratch->lender;
        lending.atOnce = scratch->lender->when == GpuTiffScratch::AskAlways;
        lending.noPause = lends == BorrowAlways;
        lending.always = lending.noPause || lending.atOnce;
        lending.storage.start();
    }
    GpuTiffScratch* const tell = scratch && scratch->askShort && borrowSwitch() == BorrowOldQuestion ? scratch : nullptr;
    if(scratch && (scratch->askShort || (!block && scratch->lender && !(lenderOf(scratch) && scratch->lender->when == GpuTiffScratch::AskAlways)))) scratch = nullptr;
    bool fill = scratch && scratch->fillBlock && !scratch->keep && scratch->base && scratch->bytes;
    // (one in a block leaves it for the read after it, as it may find no room there)
    const ToldShort told = tell || reads[0].out != toldShort.out ? ToldShort() : toldShort;
    if(!scratch) toldShort = ToldShort();
    std::string why;
    const Api* a = api(&why);
    if(!a){
        errString = gpuText("GPU reads cannot run here: "+why);
        return 1;
    }
    // (under way until its end: counted in the process from here (releaseBuffers), and in its context once that is
    // known (inFlight.enter, below), until it leaves the counts in the frees at its end, after them or as it keeps its
    // buffers (see freeOrKeep, RoomTurn), or else as it returns)
    CallInFlight &inFlight = keeps.inFlight.make();
    // (the thread's capture mode relaxed for the call, so that it runs beside a CUDA graph capture and leaves it valid:
    // see CaptureRelaxed; made before Give below, so that it outlives Give's waits and frees, and those that wait for a block, see AfterBack)
    keeps.relaxed.make(a);
    // (the turn of a read that waits for the other calls' end for want of GPU memory: see RoomTurn and again, below;
    // it outlives Give's frees and ends before inFlight)
    RoomTurn turn;
    const int threads = threadsGiven > 0 ? threadsGiven : std::max(1, omp_get_max_threads());
    lending.threads = threads;
    CUstream s = (CUstream)stream;
    // CPPTIFF_GPU_PROFILE: where the read's time went, to stderr
    const bool profile = profileOn();
    // (CPPTIFF_GPU_STRICT=1: a read whose zstd or deflate strips would be decoded on the host for want of nvCOMP (not
    // found, refused, turned off, lacking that codec's decompression, or not running on this GPU or driver) fails instead; every other route to the CPU stays. CPPTIFF_GPU_TEST_NO_CPU=1, for
    // the tests only: a read that would be read on the CPU fails instead, so that a GPU path that does not work cannot
    // pass for one that does)
    const bool strict = std::getenv("CPPTIFF_GPU_STRICT") && std::atoi(std::getenv("CPPTIFF_GPU_STRICT")) == 1;
    const bool noCpu = std::getenv("CPPTIFF_GPU_TEST_NO_CPU") && std::atoi(std::getenv("CPPTIFF_GPU_TEST_NO_CPU")) == 1;
    double tInfo = 0, tPlan = 0, tFill = 0, tWait = 0, tCpu = 0;
    uint64_t bRaw = 0, bGpu = 0, bGpuOut = 0, bHost = 0, bLzw = 0, bLzwOut = 0, nCpu = 0;
    size_t nParts = 0, partsLent = 0;     // (partsLent: those that ran each in a block of its own, see askForPart)
    size_t nPlans = 0;   // (how often the parts were planned from all the strips: see plan)
    // (for CPPTIFF_GPU_PROFILE: nvCOMP's temporary memory for zstd strips: what it named and what its strips' shares add up to
    // in the part that needs the most, by which version's line of zstdwork.h's table (0: the careful one), and the most given)
    // (and the most calls of nvCOMP for the zstd strips of a part)
    uint64_t zstdNamed = 0, zstdCounted = 0, zstdGiven = 0;
    uint32_t zstdAs = 0;
    size_t zstdCalls = 0;
    // (for CPPTIFF_GPU_PROFILE: the parts' limit, the free memory it took and how that was had; the time, taken where the
    // call's work is done, and the line printed once the call has ended, after its frees)
    uint64_t partLimit = 0, freeUsed = 0;
    const char* freeHow = "not asked";
    // A read that the GPU lacks the memory for (see reserveDevice and again, below). exact: its buffers are made of the
    // bytes asked from now on; tight: one part in flight, in slot one, room made and parts cut (down to tightCap);
    // noMemory: it was short of GPU memory, and gives back its slots' GPU buffers as it ends (see holdNothing); freedIdle: whether
    // the library's idle buffers were freed the last time it made room; waited: it has waited for the other calls, and
    // the part it last waited for is in turn, see RoomTurn::mayWait. fc:
    // its count of the free memory (see FreeCount).
    bool exact = false, tight = false, noMemory = false, freedIdle = false, waited = false;
    int one = 0;
    uint64_t tightCap = 0;
    FreeCount fc;
    fc.looksAgain = true;
    double tAll = 0, tGate = 0;   // (tGate: the time it waited at its entry for a call short of GPU memory)
    bool done = false;
    // (whether strips of the read go to the host as nvCOMP's start is short of GPU memory, set as that is decided:
    // the profile line, and GpuTiffScratch's point 11, also where the read then fails)
    bool startShortAny = false;
    bool checkFailed = false;                 // (whether the check of nvCOMP's output found a strip wrong, see ct_check)
    // (whether parts of it had no GPU buffers, see toPinned)
    bool pinnedRoute = false;
    // (whether it was planned to go two parts at a time through what little memory is free, see ownStreams)
    bool twoAtATime = false;
    // (or to have room for all of it as its zstd strips are counted, though not by the size nvCOMP names)
    bool byCountWhole = false;
    size_t pinnedParts = 0, copiedParts = 0, nCopies = 0, nPieces = 0;
    // (why GPU work of the call's may still run as it returns, when it may: its error then says so first; lostAny says
    // so even where the text could not be made, as for want of host memory)
    std::string lostWhy;
    bool lostAny = false;
    // (the read's context, once it is counted in it: for the error of a read that ends for want of GPU memory)
    Ctx* entered = nullptr;
    // GPU memory lent to the read (scratch, see GpuTiffScratch): the places of the parts its slots hold in it (owners 1
    // and 2, by slot), and what they needed; bufs: the GPU buffers of the part each slot holds (the block's, the slot's
    // own, or the read's own); mine: the buffers the read made for itself alone, by slot (freed at its end, never put in a
    // slot); planNeed: the most two neighbouring parts of its plan need laid out in a block; ownMade, slotsHold: for
    // CPPTIFF_GPU_PROFILE. needed and used are set on every return (report)
    Lent lent;
    PartBufs bufs[2], mine[2];
    mine[0].from = mine[1].from = 2;
    uint64_t planNeed = 0, ownMade = 0, slotsHold = 0;
    // (a kept read's scratch once it goes as one with none: only for what it is told, see below)
    const GpuTiffScratch* kept = nullptr;
    // (whether the GPU buffers it makes in its slots go as it ends, and what the slots held before it)
    bool ownFreed = false;
    CUdeviceptr slotsHeld[2][4] = {};
    size_t slotsBytes[2][4] = {};
    // (borrows: the read runs in a block that its lender gave it, with askedScratch for its scratch from there on; for a caller that passed a scratch
    // of its own, needed is what the read's own plan takes, ownNeed, and used stays 0: that scratch had no block)
    bool borrows = false;
    uint64_t ownNeed = 0;
    GpuTiffScratch askedScratch;
    struct Report {
        GpuTiffScratch* s; const Lent &l; const uint64_t &plan; const bool &startShort, &borrows; const uint64_t &own;
        ~Report(){
            if(s){ s->needed = borrows ? own : std::max(plan, l.needed); s->used = borrows ? 0 : l.used; s->startShort = startShort; }
        }
    } report{scratch, lent, planNeed, startShortAny, borrows, ownNeed};
    try{
        // Every read's output in one context, the one the GPU work runs in
        for(const auto &r : reads) requireGpuMemory(a, r.out, "\""+r.fileName+"\": its output");
        const CUcontext ctx = memoryContext(a, reads[0].out);
        for(const auto &r : reads)
            if(memoryContext(a, r.out) != ctx) throw Fail("the reads' outputs are on more than one GPU (CUDA context)");
        CtxScope scope(a, ctx);
        // (lent memory that is not device memory of the outputs' context: fails here, with nothing queued)
        if(scratch && scratch->base && scratch->bytes){
            std::string w;
            if(!lentMemoryOk(a, scratch->base, scratch->bytes, ctx, w)) throw Fail("GPU read: the GPU memory lent to this read (GpuTiffScratch) "+w);
            lent.set(scratch->base, scratch->bytes);
        }
        // (a stream that is being captured into a CUDA graph, or the legacy default stream beside a capture of a stream
        // that synchronizes with it: fails here, with nothing set up or queued and the capture as it was)
        // (not the second run of a call: it queues nothing there but for a file that goes to the CPU, and a capture begun since the first run is none of its)
        if(!lending.second) checkCallerStream(a, s, "read");
        // (an earlier call's work that timed out still running in this context: this call fails at once, before it
        // allocates, frees or queues anything, which could wait for that work; it queued nothing, so its outputs are
        // untouched. Work set aside in other contexts, on this GPU or another, does not hold it up)
        Ctx* found = &context(a, ctx);
        // (while a call short of GPU memory waits in this context for its calls under way to end, this one waits here,
        // not yet counted in it, until that call has made its room or this one's time limit has passed; then the
        // context is looked up again, in case it was reset meanwhile)
        if(roomWantedNow(*found)){
            const auto tg = std::chrono::steady_clock::now();
            waitAtGate(*found, gateSeconds(0));
            tGate = secondsSince(tg);
            // (a capture begun on its stream meanwhile is refused before anything is recorded there)
            if(!lending.second) checkCallerStream(a, s, "read");
            found = &context(a, ctx);
        }
        Ctx &c = *found;
        // (counted in c from here: before it takes a slot, sets anything up or queues anything in c)
        inFlight.enter(c);
        entered = &c;
        mk.ctx = &c;
        // (for a read that may ask its lender, the event on the caller's stream comes here, before the directories, and tells later whether
        // the program's work there is done; its partner only with no other call under way, whose work on the same stream would hold it back)
        // (not the second run of a call, which goes by the first one's: see Lending)
        if(lending.who && !lending.second){
            lending.c = &c;
            lending.events.begin(a, ctx, s, othersUnderWay(c) ? nullptr : (CUstream)c.lend.askStream.load());
        }

        // What each file is, and its slices
        auto t0 = std::chrono::steady_clock::now();
        std::vector<ReadState> rs(reads.size());
        TiffInfos infos;
        StorageSeen::Share infoShare(lending.storage);
        for(size_t i = 0; i < reads.size(); i++){
            ReadState &q = rs[i];
            q.r = &reads[i];
            uint8_t bad;
            bad = infos.get(reads[i].fileName, q.info);
            if(bad == 1) throw Fail("File \""+reads[i].fileName+"\" cannot be opened");
            if(bad && reads[i].zRange.empty())
                throw Fail(tiffCutShort(reads[i].fileName, q.info, "the slice range {0, "+std::to_string(q.info.z)+"}"));
            const TiffInfo &info = q.info;
            if(info.bits != 8 && info.bits != 16 && info.bits != 32 && info.bits != 64)
                throw Fail("\""+reads[i].fileName+"\": "+std::to_string(info.bits)+"-bit samples cannot be read");
            uint64_t start = 0, z = info.z;
            const std::vector<uint64_t> &zr = reads[i].zRange;
            if(zr.size()){
                const uint64_t end = zr.size() == 2 ? zr[1] : zr[0] + 1;
                if(zr.size() > 2 || zr[0] >= end || end > info.z)
                    throw Fail("\""+reads[i].fileName+"\": slices ["+std::to_string(zr[0])+", "+std::to_string(end)+
                               ") are not in the file, which has "+std::to_string(info.z));
                start = zr[0];
                z = end - start;
            }
            q.start = start;
            q.z = z;
            q.es = info.bits/8;
            uint64_t b = 0;
            // (the CPU reader's messages, word for word: an ImageJ stack's data then cannot fit in the file)
            if(!mulFits(info.x, info.y, b) || !mulFits(b, info.samples, b) || !mulFits(b, q.es, b) || !mulFits(b, z, b))
                throw Fail(info.imageJ ? "File \""+reads[i].fileName+"\" ends before its image data does"
                                       : "File \""+reads[i].fileName+"\" is "+std::to_string(info.x)+" x "+std::to_string(info.y)+" x "+
                                         std::to_string(z)+" pixels, more bytes than memory can hold");
            const uint64_t out = caller.outBytes && i < caller.outBytes->size() ? (*caller.outBytes)[i] : 0;
            if(out && b != out)
                throw Fail("File \""+reads[i].fileName+"\" was changed while it was read: out was made for "+std::to_string(out)+
                           " bytes, and the file's slices now have "+std::to_string(b));
            q.bytes = b;
        }

        infoShare.end();
        tInfo = secondsSince(t0);
        // Every read's units, and the reads the GPU path does not take
        t0 = std::chrono::steady_clock::now();
        Handles hs(threads, rs);
        std::vector<Planned> units;
        // (the call's one look at the free memory in the short second, made only where an unstarted codec meets it)
        ShortLook shortLook;
        for(size_t i = 0; i < rs.size(); i++){
            const size_t before = units.size();
            // (a call passed lent memory, keep or not: it can be asked to give its allocator's cache back, see nvcompFor)
            // (not one whose caller says its allocators cache nothing: as a call with no scratch, GpuTiffScratch's point 10)
            rs[i].lending = scratch != nullptr && !scratch->nothingCached;
            rs[i].shortLook = &shortLook;
            if(!planRead(rs[i], (uint32_t)i, a, c, hs, threads, strict, units, lending.storage)){
                units.resize(before);
                rs[i].cpu = true;
                hs.close((uint32_t)i);
            }
            // (strict mode fails a read the GPU path takes; one that goes to the CPU reader for another reason, such as a
            // layout the GPU path does not take, goes there whichever of its directories were planned before that was
            // found, so that the answer does not depend on the threads' order)
            else if(!rs[i].strictWhy.empty()) throw GpuFail(rs[i].strictWhy);
            startShortAny = startShortAny || rs[i].startShort;
        }
        // (each read's last unit, after which its handles are closed)
        std::vector<size_t> lastUnit(rs.size(), 0);
        bool needs[NCodecs] = {false, false};   // (nvCOMP's zstd, its deflate)
        for(size_t i = 0; i < units.size(); i++){
            lastUnit[units[i].read] = i;
            needs[Zstd] = needs[Zstd] || units[i].how == GpuZstd;
            needs[Deflate] = needs[Deflate] || units[i].how == GpuDeflate;
        }
        if(needs[Zstd] || needs[Deflate]) setAlignments(a, c);

        tPlan = secondsSince(t0);
        for(const Planned &q : units){
            if(q.how == Raw) bRaw += q.stored;
            else if(q.how == Host) bHost += q.decoded;
            else if(q.how == GpuLzw){ bLzw += q.stored; bLzwOut += q.least; }
            else{ bGpu += q.stored; bGpuOut += q.least; }
        }
        // Unit q, which the GPU was to decode, decoded on the host, libtiff undoing its predictor and byte order
        auto toHost = [&](Planned &q){
            // (the profile line's counts follow)
            (q.how == GpuLzw ? bLzw : bGpu) -= q.stored;
            (q.how == GpuLzw ? bLzwOut : bGpuOut) -= q.least;
            bHost += q.least;
            q.decoded = q.least;
            q.how = Host;
            q.u.swap = 0;
            q.u.predictor = PREDICTOR_NONE;
        };
        // Every unit from first on whose codec has not started in c (zstd's or deflate's decompressor), or is one of codecs, or is
        // of any (all), decoded on the host, libtiff undoing its predictor and byte order; whether there was one
        auto hostUnits = [&](const size_t first, const bool* codecs = nullptr, const bool all = false) -> bool {
            const bool zstd = codecs ? codecs[Zstd] : c.nvZstd.load() != NvStarted, deflate = codecs ? codecs[Deflate] : c.nvDeflate.load() != NvStarted;
            bool changed = false;
            for(size_t i = first; i < units.size(); i++){
                Planned &q = units[i];
                if((q.how == GpuZstd && (zstd || all)) || (q.how == GpuDeflate && (deflate || all)) || (q.how == GpuLzw && all)){
                    toHost(q);
                    changed = true;
                }
            }
            return changed;
        };
        // Whether the read, where nvCOMP's start finds too little GPU memory, asks its caller for more or to give its
        // allocator's cache back (asks): one passed lent memory, not said to cache nothing (GpuTiffScratch's point 10), whose
        // strips the GPU decodes enough faster than its CPUs to be worth that (startWorth, point 12). One that is not worth it
        // (notWorth) goes to the CPU there as a read with no scratch does, its strips decoded into the block it holds. Decided
        // once, here, and only while a codec it needs has not started in c, or started on GPU memory that the caller's
        // allocators gave back (given): there one passed lent memory and not worth it goes to the CPU too, as in a program
        // that lends nothing (nvOnGivenBack). Later reads do none of this. Not with CPPTIFF_GPU_STRICT, where the CPU is no
        // answer
        const uint64_t gpuOut = bGpuOut;
        bool asks = scratch != nullptr && !scratch->nothingCached, notWorth = false;
        const bool given = scratch && c.nvGivenLook.load(std::memory_order_relaxed);
        bool unused[NCodecs], onGiven = false;
        for(const int k : {Zstd, Deflate}) unused[k] = needs[k] && (nvDecState(c, k).load() == NvNotUsed || (given && c.nvGivenFor[k].load()));
        if((asks || given) && !strict && (unused[Zstd] || unused[Deflate])){
            uint64_t strips[NCodecs] = {0, 0}, bytes[NCodecs] = {0, 0};
            for(const Planned &q : units){
                if(q.how != GpuZstd && q.how != GpuDeflate) continue;
                const int k = q.how == GpuZstd ? Zstd : Deflate;
                strips[k] += unused[k];
                bytes[k] += unused[k] ? q.least : 0;
            }
            // (the CPUs its threads can run on: the CPU route has no more. For tests, CPPTIFF_GPU_TEST_FAIL=startworth:0:
            // every read worth it)
            const int cpus = std::min(threads, omp_get_num_procs());
            const bool worth = startWorth(Zstd, strips[Zstd], bytes[Zstd], cpus) ||
                               startWorth(Deflate, strips[Deflate], bytes[Deflate], cpus) || testHook("startworth", 0);
            notWorth = asks && !worth;
            onGiven = given && !worth;
            asks = asks && worth;
            // (in the short second it goes to the CPU at once, as nvcompFor sends a read with no scratch there; so does one
            // worth it that nvcompFor let through, its caller asked before, where the free memory does not hold the start)
            bool cpuNow = notWorth && nvShortNow(c);
            for(const int k : {Zstd, Deflate})
                cpuNow = cpuNow || (asks && nvShortNow(c) && needs[k] && nvDecState(c, k).load() == NvNotUsed &&
                                    shortSecondRule(c, true, k) == ShortAsk && !shortLookFits(a, c, &shortLook, k));
            if(cpuNow && hostUnits(0)){
                const uint64_t need = c.nvShortNeed.load(std::memory_order_relaxed);
                noteHostDecodeForMemory(nvStartShortWhy(need, need, c.nvShortFree.load(std::memory_order_relaxed)),
                                        strips[Zstd] && strips[Deflate] ? "zstd and deflate" : strips[Zstd] ? "zstd" : "deflate");
                startShortAny = true;
            }
        }
        // A read with a GpuTiffScratch but no block, that has nothing to ask its caller for: from here on as one with no scratch, whose way it then
        // goes also where GPU memory is short, but that what it needs and startShort are reported (GpuTiffScratch's point 5) and that with keep false the GPU buffers it made are freed as it ends (ownFreed). So it is lent no block in this call: a
        // caller sees by needed which reads to lend one. Not one that may still ask (nvCOMP's start short, the caller's allocators holding memory, not asked for that start before).
        // (where the caller's allocators were asked to give memory back, one not worth the start is still judged by what is free without that, see nvOnGivenBack)
        // (nor is there anything to ask for where the free memory holds the start by itself, looked at once here: if the driver refuses it all the same, the read goes to the CPU as with
        // no scratch, and a later one asks. Not where the caller may lend the buffers beside the start (keep false), nor with CPPTIFF_GPU_STRICT, where that read would fail)
        const bool lookFirst = scratch && !block && asks && scratch->keep && !strict;
        bool mayAsk = false;
        for(const int k : {Zstd, Deflate}) mayAsk = mayAsk || (asks && unused[k] && !c.nvGiveBackAsked[k].load() && !(lookFirst && shortLookFits(a, c, &shortLook, k)));
        const bool mayGive = asks;
        if(scratch && !block && !mayAsk){
            kept = scratch;
            ownFreed = !kept->keep;
            scratch = nullptr;
            toldShort = ToldShort();
            asks = notWorth = false;
        }
        // (a read passed lent memory that asks its caller for nothing, in the second after a read no bigger found room in c for
        // the start but not for its buffers beside it: to the CPU at once, see nvBesideFor)
        if(scratch && !asks && !strict && nvBesideNow(c, bGpuOut) && hostUnits(0)){
            noteHostDecodeForMemory(nvStartShortWhy(c.nvBesideNeed.load(std::memory_order_relaxed), c.nvBesideStart.load(std::memory_order_relaxed),
                                                    c.nvBesideFree.load(std::memory_order_relaxed)),
                                    unused[Zstd] && unused[Deflate] ? "zstd and deflate" : unused[Zstd] ? "zstd" : "deflate");
            startShortAny = true;
        }
        // (a read that fills its block starts no part of nvCOMP: the start's memory stays taken, where the read of a caller with
        // no scratch, with buffers of its own there, may find no room for it. The strips go to the CPU: GpuTiffScratch's point 14)
        if(fill && (unused[Zstd] || unused[Deflate])){
            if(strict) throw GpuFail("Not enough GPU memory for this read (nvCOMP has not started on this GPU, and a read in a block does not start it; CPPTIFF_GPU_STRICT)");
            const uint64_t start = nvStartNeed(c, unused[Zstd]);
            if(hostUnits(0, unused))
                noteHostDecodeForMemory(nvStartShortWhy(start, start, freeMemoryLast(c)), unused[Zstd] && unused[Deflate] ? "zstd and deflate" : unused[Zstd] ? "zstd" : "deflate");
        }
        // Parts of at most partMax bytes of staging and of decoded bytes (a unit bigger than that is a part of its
        // own), two of them at a time: the host fills one while the GPU works on the other. nvCOMP decompresses a
        // batch's streams side by side, so a part holds about 4 streams for each of the GPU's multiprocessors: with
        // strips of 2 MB, parts of 256 MB gave a B200 127 at a time, and zstd read 2.3 times as fast in parts of
        // 1 GB; parts of 256 MB at least (smaller ones overlap the host's reading and the GPU's work more: deflate
        // strips of 256 KB read 1.2 times as fast in them as in parts of 1 GB), at most 1 GB, and no more than an
        // eighth of the GPU's free memory (readPartLimit). CPPTIFF_GPU_PART_MAX_MB sets it instead. The free memory is
        // the one the library knows (freeMemoryKnown: asked when its buffers in this context last changed), as the query
        // waits behind other processes' driver calls on any GPU of the machine, at times for seconds: a read whose
        // parts fit the buffers its slots hold asks nothing; one that has no figure, or whose parts do not fit, asks
        // before it allocates anything and plans its parts again from the answer (askAgain below), as 1.9.1 planned
        // every read, and asks once more as it ends (freeOrKeep). So does one that the figure cuts into more parts than it
        // need have, whether they fit or not (couldBeFewer).
        // A read short of GPU memory: each part's GPU buffers are made together (reservePart), before its host work or, at
        // ease, once its strips are read (takeTurn). A part with no room for them, none of its GPU work queued, is tried again (again): the
        // read's GPU work so far ends, it goes on with one part in flight, frees the library's idle GPU buffers when no
        // other GPU read or write is under way (makeRoom), and cuts its parts down to what the free memory holds (not
        // below 8 MiB or a quarter of its limit, nor one unit); if its smallest part still has no room it waits for the
        // other calls under way to end (RoomTurn), once a part and up to its time limit in all, and then fails with its sizes
        // (noMemoryText), keeping none of its GPU buffers. Its buffers are then made of the bytes asked, without the
        // quarter more that calls at ease add. A read at ease does none of this and asks nothing more. (One found short before its first part goes
        // two parts at a time where two smaller ones have room, see ownStreams, and does this only where one of them finds none)
        // (tailBytes: of the image's rows in short last strips that have more room than these; onHost: of those that the host decodes, see tailsToHost)
        uint64_t codecBytes = 0, codecUnits = 0, imageBytes = 0, unitMost = 0, tailBytes = 0, onHost = 0;
        auto countUnits = [&](){
            codecBytes = codecUnits = imageBytes = unitMost = tailBytes = onHost = 0;
            for(const Planned &q : units){
                if(q.how == GpuZstd || q.how == GpuDeflate || q.how == GpuLzw){ codecBytes += q.decoded; imageBytes += q.least; codecUnits++; }
                if(q.least < q.decoded) tailBytes += q.least;
                if(q.was != Raw) onHost += q.least;
                unitMost = std::max({unitMost, q.stored, q.decoded});
            }
        };
        countUnits();
        const bool limitSet = std::getenv("CPPTIFF_GPU_PART_MAX_MB") && *std::getenv("CPPTIFF_GPU_PART_MAX_MB");
        // (byRows: a file whose strips' room is at least a quarter more than the image's rows, for its short last strips: its parts are cut by the
        // image's rows, with the limit of these, where what they need, with the whole room, fits the free memory; else by the room as others' are)
        bool byRows = !scratch && !limitSet && codecBytes - imageBytes >= imageBytes/4 && codecUnits;
        auto limitFor = [&](const uint64_t f){ return readPartLimit(byRows ? imageBytes : codecBytes, codecUnits, c.sms, f); };
        // The short last strips of such a file decoded on the host: their rooms, which double what a part takes, are what makes a read short of memory go in
        // twice the parts. From then on it is planned as one of a file without them. Not with CPPTIFF_GPU_STRICT=1. Only where the host has next to
        // nothing to do: tailsTiny, where they are at most 1/512 of the image a CPU (one row of 1,025: whatever the CPUs)
        const bool tailsTiny = byRows && !strict && tailBytes*512 <= imageBytes*(uint64_t)std::min(threads, omp_get_num_procs());
        auto tailsToHost = [&](){
            for(Planned &q : units) if(q.least < q.decoded){
                q.was = q.how;
                q.plain = !(q.u.swap && q.u.es > 1) && q.u.predictor == PREDICTOR_NONE;
                toHost(q);
            }
            countUnits();
            byRows = false;
        };
        uint64_t partMax = 0;
        std::vector<Part> parts;
        uint64_t soloStagingMax = 0;   // (the most a part of several units stages)
        uint64_t stagingLimit = 0;     // (the same, the limit a read short of GPU memory cuts its parts below)
        // (the units from first on cut into parts of at most stagingCap bytes of staging and decodedCap of decoded bytes,
        // a unit bigger than that a part of its own; appended to parts, each laid out, for the check of whether it fits:
        // see partFits)
        bool packed = false;   // (see layOut: once the read places its parts from pinned memory, see toPinned)
        // (trying: a plan that is not run as it is, its parts only sized, from weights; see planOwn)
        // (onlySized: such a plan is there now)
        std::vector<Weight> weights;
        bool trying = false, onlySized = false;
        // (cutInto: the cutting alone)
        auto cutInto = [&](std::vector<Part> &to, size_t first, uint64_t stagingCap, uint64_t decodedCap){
            Part p;
            p.begin = first;
            uint64_t st = 0, de = 0;
            auto weigh = [](const Planned &q){
                Weight x;
                x.stored = q.stored;
                x.decoded = q.decoded;
                x.least = q.least;
                x.kind = q.how == GpuZstd ? Zstd : q.how == GpuDeflate ? Deflate : q.how == GpuLzw ? LzwKind : -1;
                x.listed = q.u.predictor == PREDICTOR_HORIZONTAL;
                x.tail = q.was == GpuZstd;
                return x;
            };
            if(trying && weights.empty()) for(const Planned &q : units) weights.push_back(weigh(q));
            for(size_t i = first; i < units.size(); i++){
                const Weight x = trying ? weights[i] : weigh(units[i]);
                const uint64_t sb = (x.kind >= 0 ? x.stored : x.decoded) + 64;
                const uint64_t db = x.kind >= 0 ? (byRows ? x.least : x.decoded) + 64 : 0;
                if(i > p.begin && (st + sb > stagingCap || de + db > decodedCap)){
                    p.end = i;
                    to.push_back(p);
                    p = Part();
                    p.begin = i;
                    st = de = 0;
                }
                st += sb;
                de += db;
            }
            p.end = units.size();
            if(p.end > p.begin) to.push_back(p);
        };
        auto cutParts = [&](size_t first, uint64_t stagingCap, uint64_t decodedCap){
            const size_t was = parts.size();
            cutInto(parts, first, stagingCap, decodedCap);
            for(size_t j = was; j < parts.size(); j++){
                if(trying) parts[j] = sized(weights, parts[j].begin, parts[j].end, c);
                else layOut(units, parts[j], c, packed);
            }
            onlySized = trying;
            nParts = parts.size();
        };
        // (the tried plan is the read's: its strips are given their places, what nvCOMP said of its parts kept)
        auto layParts = [&](){
            trying = onlySized = false;
            for(Part &p : parts){
                Part q;
                q.begin = p.begin;
                q.end = p.end;
                layOut(units, q, c, packed);
                // (tests: a part sized as it is laid out. Its end room can have been made bigger since, see tempAsk)
                const uint64_t more = p.behind - q.behind;
                if(testHook("sized", 0) && (q.staging != p.staging || q.decoded + more != p.decoded || q.endMark + (q.endMark ? more : 0) != p.endMark || q.cutRoom != p.cutRoom || q.cutOver != p.cutOver || q.nList != p.nList ||
                                            std::memcmp(q.nGpu, p.nGpu, sizeof q.nGpu) || std::memcmp(q.maxChunk, p.maxChunk, sizeof q.maxChunk) ||
                                            std::memcmp(q.total, p.total, sizeof q.total)))
                    throw GpuFail("a part is not sized as it is laid out");
                q.behind += more;
                q.endMark += q.endMark ? more : 0;
                q.decoded += more;
                for(int k = 0; k < NCodecs; k++){ q.tempNeed[k] = p.tempNeed[k]; q.tempAsked[k] = p.tempAsked[k]; }
                q.tempNamed = p.tempNamed;
                q.lent = p.lent;
                q.lentNeed = p.lentNeed;
                p = q;
            }
        };
        // (the most that a part of several units stages where parts hold at most most bytes: see plan)
        auto stagingFor = [&](const uint64_t most){
            for(const Planned &q : units)
                if(q.how == Host && q.was == Raw) return std::min<uint64_t>(most, std::max<uint64_t>(keptPinnedCap()/8*3, (uint64_t)64 << 20));
            return most;
        };
        // (the parts, each laid out, for a free memory of freeMem: 0 for none known. plannedFor: that of the last plan)
        uint64_t plannedFor = 0;
        // (ends: the parts to end there, rather than cut by the limits)
        auto plan = [&](uint64_t freeMem, const std::vector<size_t>* const ends = nullptr){
            plannedFor = freeMem;
            nPlans++;
            partMax = limitSet ? std::max<uint64_t>(1, envNumber("CPPTIFF_GPU_PART_MAX_MB", 256, (uint64_t)1 << 30)) << 20
                               : limitFor(freeMem);
            partLimit = partMax;
            // (a read that decodes strips on the host: its parts stage at most 3/8 of CPPTIFF_GPU_KEEP_MB's cap (their
            // pinned staging; the bytes decoded on the GPU keep partMax), so that with the quarter growPinnedLater adds
            // a slot's pinned buffer stays under half of the cap and a read that ends alone keeps it: letting go of 1 GB
            // parts' buffers and pinning them again took a mixed batch 1.09 times as long a call; parts of 3/8 of the
            // cap made it 0.92 times as long as 1.8.2's, its host decoding overlapping the GPU's work more. Not below
            // 64 MB (a cap under about 171 MB, as CPPTIFF_GPU_KEEP_MB=0): parts of a strip or two would decode on one
            // thread; their buffers are then let go as such a read ends alone. (With such a cap its parts staged as much
            // as other reads' parts, up to 1 GB, which it pinned and let go each call.))
            const uint64_t stagingMax = stagingFor(partMax);
            soloStagingMax = stagingLimit = stagingMax;
            parts.clear();
            if(!ends){ cutParts(0, stagingMax, partMax); return; }
            size_t from = 0;
            for(const size_t end : *ends){
                Part p;
                p.begin = from;
                p.end = from = end;
                layOut(units, p, c, packed);
                parts.push_back(p);
            }
            nParts = parts.size();
        };
        // (the first plan: from the free memory known, or asked now when none is; a read whose limit the variable sets
        // asks nothing)
        bool askedNow = false;
        uint64_t freeMem = limitSet ? 0 : freeMemoryKnown(c);
        // (a read with no block that goes as one with no scratch, in the second after such reads of its size found no room for nvCOMP's start: planned by what
        // they found; and one that looked in this call already, by that. gpuOut: what the GPU was to decode)
        // (only while a codec of the read has not started: one that another read started meanwhile, as memory came free, needs that room no more)
        bool sure = false, starts = false;
        for(const int k : {Zstd, Deflate}) starts = starts || (needs[k] && nvDecState(c, k).load() == NvNotUsed);
        uint64_t foundFree = !kept || strict || onGiven || !starts ? 0 : startShortAny && shortLook.asked ? freeMemoryLast(c) : nvKeptNow(c, gpuOut, sure);
        // (one look all the same, in the second of those reads, and in each that is worth the start and whose caller did not say that its allocators cache nothing, as
        // in the short second: no more is free, and the call looks no more; more is news, and it goes on as with no scratch. Less is what buffers of the library
        // hold, or what others took: no room all the more. Not where what counts is memory given back, see onGiven)
        if(foundFree && (mayGive || !sure) && !startShortAny){
            const uint64_t f = shortLook.asked ? freeMemoryLast(c) : askFreeMemory(a, c);
            if(f > foundFree){
                foundFree = 0;
                askedNow = !limitSet;
                freeMem = limitSet ? 0 : f;
            }
        }
        if(foundFree && !limitSet){
            freeMem = foundFree;
            askedNow = true;
        }
        // (a look at the free memory that the driver holds up is as long whichever way the read goes: not in what the forecast is taught)
        if(!limitSet && !freeMem){
            const Lending::Making making(lending);
            freeMem = askFreeMemory(a, c);
            askedNow = true;
        }
        const bool asTold = !scratch && !limitSet && told.c == &c;
        if(asTold){
            freeMem = told.planB;
            askedNow = true;
        }
        auto noteFree = [&](uint64_t f){
            freeUsed = f;
            freeHow = limitSet ? "not asked" : !f ? "asked, no answer" : askedNow ? "asked" : "as last asked";
            // (a figure asked in this call: what its reservations count against, see reserveDevice)
            if(askedNow){ fc.known = f != 0; fc.bytes = f; }
        };
        noteFree(freeMem);
        // (with the limit set the plan needs no figure: its reservations and again go by it)
        fc.found = foundFree;
        // (a read that fills its block plans as for plenty of memory: GpuTiffScratch's point 14)
        auto planFor = [&](const uint64_t f){ return fill ? std::max(f, c.memTotal.load()) : f; };
        // (short: where the free memory, with what the library's own buffers hold of it, cuts parts smaller than plenty does. So the reads of a loop, whose
        // buffers come and go, all go one way. By a figure of this call: the one kept may be from before another program gave memory back)
        auto cutsParts = [&](){
            uint64_t device = 0, pinned = 0;
            heldBytes(c, device, pinned);
            return freeMem && readPartLimit(codecBytes, codecUnits, c.sms, freeMem + device) < readPartLimit(codecBytes, codecUnits, c.sms, c.memTotal.load());
        };
        if(tailsTiny && cutsParts()){
            if(!askedNow){
                askedNow = true;
                { const Lending::Making making(lending); freeMem = askFreeMemory(a, c); }
                noteFree(freeMem);
            }
            if(cutsParts()) tailsToHost();
        }
        plan(planFor(freeMem));
        if(asTold) noteFree(told.freeB);
        // (a read whose parts do not fit its slots' buffers, which has not asked yet: asks now, before its first
        // allocation, and plans its parts again when the limit differs)
        auto askAgain = [&](){
            if(limitSet || askedNow) return;
            askedNow = true;
            uint64_t f = 0;
            { const Lending::Making making(lending); f = askFreeMemory(a, c); }
            noteFree(f);
            if(limitFor(planFor(f)) != partMax) plan(planFor(f));
        };
        // (and one that the figure kept cuts into more parts than it need have asks now: see couldBeFewer)
        uint64_t staged = 0, decoded = 0;
        for(const Part &p : parts){ staged += p.staging; decoded += p.decoded - frontOf(p); }
        if(byRows) decoded -= std::min(decoded, codecBytes - imageBytes);
        if(couldBeFewer(parts.size(), std::max(staged, decoded), partMax, limitFor(c.memTotal.load()))) askAgain();
        uint64_t totalBytes = 0;
        for(const auto &q : rs) totalBytes += q.bytes;
        const double timeout = gpuTimeout(30.0 + (double)totalBytes/50e6);

        // (the caller's work on its stream before the call, which each slot's stream waits for from its first part work on, and which the timeout does
        // not count: see waitFor; made before the slots, which wait for it as the call ends)
        // (made with the slots' setup, below)
        // (that of a read that may ask its lender is there already, where the driver gave it, and outlives this function: see CallerEvents)
        CUevent &callerDone = lending.events.now;
        struct EventGone { const Api* a; CUevent &e; const bool here; ~EventGone(){ if(here && e){ a->cuEventDestroy(e); e = nullptr; } } } callerGone{a, callerDone, !lending.who && !lending.second};
        Slot* slots[2] = {&takeSlot(c), nullptr};
        // (the first given back if taking the second fails)
        try{ slots[1] = &takeSlot(c); }
        catch(...){ giveSlot(c, *slots[0]); throw; }
        // (whether part work went on each slot's stream in this call, and whether that work timed out or its wait failed;
        // the buffers the slots outgrew, GPU and pinned host memory, freed as the call ends: see freeOrKeep; whether a
        // unit is decoded on the host, whose slots' pinned buffers are then kept only up to a cap)
        bool queuedOn[2] = {false, false}, lostK[2] = {false, false};
        CallSlots ownSlots;
        for(int k = 0; k < 2; k++) ownSlots.take(k, *slots[k]);
        ownSlots.timeout = timeout;
        ownSlots.after = &callerDone;
        std::vector<uint64_t> laterDev, laterHost;
        bool hostRoute = false;
        // (the pinned buffer a part of one unit decoded on the host needs, where that unit alone stages more than the
        // read's parts may (soloStagingMax) and the buffer is no more than CPPTIFF_GPU_KEEP_MB's cap: kept as the read
        // ends alone, as the next read of such a file needs it again; see soloPinnedKeep)
        uint64_t hostKeep = 0;
        // (both stay as pinAsShort set them, in this call or in the one before that told the read is short: what a read short of memory lets
        // go of as it ends may not depend on where it had room after all, in a block or not)
        bool keepSet = false;
        // (whether the read allocated: it did not fit, or a buffer grew after all; it then asks the free memory again as it
        // ends, see freeOrKeep)
        bool memChanged = false;
        // Given back as the call ends. After an error, the GPU work queued on the slots' streams (after the last event,
        // too) finishes before the call returns, so that none of it writes into the outputs after: an event recorded
        // on each stream that has part work of the call is waited for (as long as a read waits for the GPU, one limit
        // for both; a slot with none waits for nothing: its stream does not wait for the caller's work either); slots
        // whose work does not finish then, or that already timed out, are set aside (until that work ends, see context)
        // and the call's error says so (lostWhy). Then the buffers the call outgrew are freed, or kept for later.
        bool ended = false;
        // (whether the call queued a copy into an output on the caller's stream: a file read on the CPU, copied after the
        // GPU's work; such a copy, like part work, may still write into out when a wait after it fails)
        bool callerCopy = false;
        // (the slots whose buffers changed places for this read, from and to, see tempForDecoded: none, one pair or two)
        int moved[2][2] = {{0, 0}, {0, 0}}, nMoved = 0;
        struct Give {
            const Api* a; Ctx &c; Slot** s; const bool &ended; const bool &callerCopy; bool* queuedOn; bool* lostK; double timeout; const CUevent &after;
            std::string &lostWhy; bool &lostAny; std::vector<uint64_t> &dev, &host; const bool &hostRoute; const uint64_t &hostKeep;
            const bool &memChanged; const uint64_t &foundFree; const FreeCount &fc; const bool &noMemory; const bool &ownFreed; const CUdeviceptr (*held)[4]; const size_t (*bytes)[4]; PartBufs* mine; uint64_t &ownMade; int &nAside; CallInFlight* ending; const CallSlots &slotsOf;
            Lending &lending; AfterBack &later; const int (*moved)[2]; const int &nMoved;
            // (the sizes too: a buffer let go of and made bigger can come back at the same address)
            bool grew(const Slot &sl, const int k) const {
                return sl.comp != held[k][0] || sl.dec != held[k][1] || sl.work != held[k][2] || sl.temp != held[k][3] ||
                       sl.compBytes != bytes[k][0] || sl.decBytes != bytes[k][1] || sl.workBytes != bytes[k][2] || sl.tempBytes != bytes[k][3];
            }
            ~Give(){
                if(!lending.used){
                    uint64_t own = 0;
                    for(int k = 0; k < 2; k++){
                        own += s[k]->compBytes + s[k]->decBytes + s[k]->workBytes + s[k]->tempBytes;
                        for(int i = 0; i < 4; i++) own += mine[k].p[i] ? mine[k].b[i] : 0;
                    }
                    if(own > c.mostOwn.load()) c.mostOwn.store(own);
                }
                CUevent wait[2] = {nullptr, nullptr};
                for(int k = 0; k < 2; k++) lostK[k] = lostK[k] || slotsOf.lost[k] || testHook("slotlost", k);
                if(!slotsOf.why.empty()){ try{ lostWhy = slotsOf.why; } catch(...){} }
                CUresult broke = (CUresult)0;     // (the first error of the calls that ask for the slots' work, one that ends the context before others)
                const auto fails = [&](const CUresult r){ if(endsContext(r) ? !endsContext(broke) : r && !broke) broke = r; return r != 0; };
                for(int k = 0; k < 2; k++){
                    Slot &sl = *s[k];
                    if(lostK[k] || !sl.done) continue;
                    const bool work = !ended && queuedOn[k] && sl.stream;
                    // (or something beside its parts still on its stream, as in a read that failed before one was queued: see
                    // CallSlots. Where the other slot's work was waited for in vain, set aside at once)
                    const bool look = !work && besideAtWork(a, sl);
                    if(look && (lostK[0] || lostK[1])) lostK[k] = true;
                    else if(work || look){
                        if(fails(a->cuEventRecord(sl.done, sl.stream))) lostK[k] = true;
                        else wait[k] = sl.done;
                    }
                    else if(fails(a->cuEventQuery(sl.done))) lostK[k] = true;
                }
                bool waitFailed = false, gone = false;
                std::string waitWhy;
                if(wait[0] || wait[1]){
                    try{ waitForAll(a, wait, 2, timeout, "read", after); }
                    catch(const std::exception &e){
                        waitFailed = true;
                        try{ waitWhy = e.what(); } catch(...){}
                    }
                    for(int k = 0; k < 2; k++) if(wait[k] && (waitFailed || a->cuEventQuery(wait[k]))) lostK[k] = true;
                }
                // (looked at before the buffers change back: slotsHeld says where each is for this read)
                const bool grown[2] = {grew(*s[0], 0), grew(*s[1], 1)};
                // (not where the slot with the other's temporary memory, or its own, for its strips is set aside, whose work may still write into it; nor where one of the two was let go
                // of or outgrown. Where only the slot that gave it is, whose own work has no use for it, it goes aside with that one, as it would have)
                for(int m = 0; m < nMoved; m++){
                    const int from = moved[m][0], to = moved[m][1];
                    if(!lostK[to] && s[from]->temp == held[from][3] && s[to]->dec == held[to][1]) tempForDecoded(c, *s[from], *s[to]);
                }
                for(int k = 0; k < 2; k++){
                    if(lostK[k]){
                        lostAny = true;
                        setAside(a, c, *s[k]);
                        nAside++;
                    }
                    else{
                        // (a read short of GPU memory keeps none: its slots' GPU buffers go with the ones it
                        // outgrew, freed with the idle slots' when it ends alone; not in a context marked "cannot tell",
                        // where nothing let go is ever freed: there they stay the slot's, for the next call)
                        // (a want of host memory there leaves the slot's buffers the slot's: dropDevice changes nothing when
                        // it throws, and this destructor must not throw)
                        // (nor does one whose caller lends but had no block for it, but for what the slots held before: see ownFreed)
                        const bool goes = ownFreed && grown[k];
                        gone = gone || goes;
                        if((noMemory || goes) && !c.cannotTell.load()){ try{ dropDevice(*s[k], dev); } catch(...){} }
                        giveSlot(c, *s[k]);
                    }
                }
                if(lostAny && lostWhy.empty()){
                    try{ lostWhy = !waitWhy.empty() ? waitWhy : unconfirmedText("read", endsContext(broke) ? errorText(a, broke) : "a CUDA error", queuedOn[0] || queuedOn[1] || callerCopy); }
                    catch(...){}
                }
                // (the buffers the read made for itself alone go with the ones it outgrew: freed now when it ends alone, else
                // kept in the context's list, also while a slot is set aside, whose work may still use them)
                // (room for them made first; should even that fail for want of host memory, a buffer that cannot be put in
                // the list stays the read's, pointer and size, and is lost with it, never freed while work may use it)
                bool made = false, own = false;
                for(int k = 0; k < 2; k++) for(int i = 0; i < 4; i++) own = own || mine[k].p[i];
                if(own){ try{ roomFor(dev, 8); } catch(...){} }
                for(int k = 0; k < 2; k++)
                    for(int i = 0; i < 4; i++) if(mine[k].p[i]){
                        try{ dev.push_back((uint64_t)mine[k].p[i]); } catch(...){ continue; }
                        ownMade += mine[k].b[i];
                        mine[k].p[i] = 0;
                        mine[k].b[i] = 0;
                        made = true;
                    }
                lending.mayRun = lostAny;
                // (a block still out: the frees come once it is back, see AfterBack)
                if(lending.out()){
                    later.a = a; later.ctx = lending.events.ctx; later.c = &c;
                    later.dev.swap(dev); later.host.swap(host);
                    later.hostRoute = hostRoute; later.hostKeep = hostKeep; later.changed = memChanged || made || gone; later.idle = noMemory && !lostAny;
                    later.ending = ending;
                    return;
                }
                // (one that went by what the reads before it found, and made no buffer on the GPU: what its frees give back is added to the figure, the driver not asked)
                const bool onlyFreed = foundFree && !fc.made && !lostAny;
                try{ freeOrKeep(a, c, dev, host, hostRoute, hostKeep, (memChanged && !onlyFreed) || made || gone, noMemory && !lostAny, ending, true); }
                catch(...){}
            }
        } give{a, c, slots, ended, callerCopy, queuedOn, lostK, timeout, callerDone, lostWhy, lostAny, laterDev, laterHost, hostRoute, hostKeep,
               memChanged, foundFree, fc, noMemory, ownFreed, slotsHeld, slotsBytes, mine, ownMade, mk.setAside, &inFlight, ownSlots, lending, keeps.after, moved, nMoved};
        // A read short of GPU memory ends with none of the library's GPU buffers held, its slots' and the idle ones, and the free memory
        // asked anew: one that borrows (it fills a block, GpuTiffScratch's point 14), one that goes to the CPU, one in small parts,
        // and one that finds no room only later. So the library's state after it is the same whether the caller lends or not, and so is
        // then all that later reads hold: were it only less where a caller lends, it could be more after the next read, planned from
        // another state. (The one place that says so: freed as the read ends, see Give)
        auto holdNothing = [&](){ noMemory = memChanged = true; };
        // (a caller that was refused memory for the reads before, and has it again: what they left goes, see GpuTiffScratch::letGo)
        if(fill || (scratch && scratch->base && scratch->letGo)) holdNothing();
        for(int k = 0; k < 2; k++){
            const CUdeviceptr q[4] = {slots[k]->comp, slots[k]->dec, slots[k]->work, slots[k]->temp};
            std::copy(q, q + 4, slotsHeld[k]);
            const size_t n[4] = {slots[k]->compBytes, slots[k]->decBytes, slots[k]->workBytes, slots[k]->tempBytes};
            std::copy(n, n + 4, slotsBytes[k]);
        }
        // (a slot not set up yet allocates: the free memory asked before it does)
        bool cold = false;
        for(const Slot* sl : slots) cold = cold || !sl->stream || !sl->done || !sl->copied || !sl->small;
        if(cold) askAgain();
        // Each slot's parts on a stream of its own, so that one part's copy to the GPU overlaps the other's
        // decompression (on the caller's stream alone, each copy waited for the part before), both after the
        // caller's work on its stream
        bool madeStream = false;   // (by this call, see where nvCOMP's start is planned)
        // (the setup short of GPU memory as a part is: see setupWithRoom)
        { const Lending::Making making(lending);
        setupWithRoom(a, c, [&](){
            // (each made into a local and kept only once made: a call that failed may leave its output set, and the setup
            // is tried again)
            if(!callerDone){ CUevent e = nullptr; ckSetup(a, a->cuEventCreate(&e, 2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate"); callerDone = e; }
            if(!lending.events.recorded) ck(a, a->cuEventRecord(callerDone, s), "cuEventRecord");
            for(Slot* sl : slots){
                if(!sl->stream){ CUstream st = nullptr; ckSetup(a, a->cuStreamCreate(&st, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate"); sl->stream = st; madeStream = true; }
                if(!sl->done){ CUevent e = nullptr; ckSetup(a, a->cuEventCreate(&e, 2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate"); sl->done = e; }
                if(!sl->copied){ CUevent e = nullptr; ckSetup(a, a->cuEventCreate(&e, 2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate"); sl->copied = e; }
                if(!sl->small){
                    void* q = nullptr;
                    ckSetupHost(a, a->cuMemHostAlloc(&q, 64, 0), "cuMemHostAlloc");
                    sl->small = static_cast<uint8_t*>(q);
                }
            }
        }, [&](std::vector<uint64_t> &dev){
            // (not in a context marked "cannot tell": nothing let go there is ever freed)
            if(c.cannotTell.load()) return;
            dropDevice(*slots[0], dev);
            dropDevice(*slots[1], dev);
        }, turn, timeout, "read", reads.size() > 1,
           laterDev, laterHost, freedIdle, noMemory, memChanged, (scratch && !scratch->nothingCached) || (kept && !kept->nothingCached)); }
        // (nvCOMP's temporary memory for part p's streams as planned: the most any of its codecs asks (most; 0: none),
        // asked on sl's stream where partFits has not asked, and kept in p; returns nvCOMP's status, 0 when it could say)
        // (counted: a read short of GPU memory by the size nvCOMP names plans its parts by what their zstd strips are thought to take, needPerByte for
        // each decoded byte, see zstdNeedPerByte. A part's temporary memory: that, but a quarter of the named size at least, so that a part whose strips
        // are all unlike those looked at goes in four or five calls of nvCOMP at most, and room for the biggest strip alone as nvCOMP names it; never
        // more than the named size. Of what that saves, up to reserveMost is room between the strips and the end mark, since nvCOMP's output is checked before it is used.
        // So behind, endMark and decoded grow as a part is asked for: read them after, see needsOf.
        // A part that was asked for before keeps the named size: the parts are planned anew once counted is set.
        // For tests, CPPTIFF_GPU_TEST_FAIL=countestimate:<percent> of the estimate, without the quarter; countreserve:<KiB> in place of reserveMost)
        bool counted = false;
        NeedPerByte needPerByte;
        // (what the look at the strips saw, once there was one: for the forecast)
        cpptiff_forecast::Work seen;
        bool looked = false;
        const uint64_t hookEstimate = testHookNumber("countestimate", 0), hookReserve = testHookNumber("countreserve", 0) << 10;
        uint64_t oneChunk = 0;
        size_t oneNamed = 0;
        // (of what nvCOMP named for a part whose strips are thought to take takes, and one for its biggest strip alone; behind: see Part)
        auto countedTemp = [&](const uint64_t named, const double takes, const uint64_t one, uint64_t &behind) -> uint64_t {
            const double thought = takes*(hookEstimate ? (double)hookEstimate/100 : 1);
            const uint64_t planned = std::min(named, countGiven(std::max<uint64_t>({(uint64_t)thought, hookEstimate ? 0 : named/4, one})));
            behind = std::max(endGap, std::min(hookReserve ? hookReserve : reserveMost, (named - planned)/4096*4096)) - endGap;
            return planned;
        };
        // (what one of the small frames beside a part's zstd strips takes, counted as a strip's: 0 where this build's need is not known, where no strip goes to it)
        const uint64_t fillWork = [&](){
            cpptiff_forecast::Work w;
            return cpptiff_forecast::addFrame(w, fillFrame, sizeof fillFrame, fillBytes) ? cpptiff_forecast::workBytes(w, zstdCountVersion(a), 0) : 0;
        }();
        auto tempAsk = [&](Part &p, const Slot &sl, size_t &most) -> int {
            most = 0;
            for(int codec = 0; codec < NCodecs; codec++){
                if(!p.nGpu[codec]) continue;
                if(!p.tempAsked[codec]){
                    NvcompOpts o{};
                    size_t temp = 0;
                    if(a->tempSize6[codec]) queuedBeside(sl.stream);
                    const int tr = a->tempSize6[codec] ? a->tempSize6[codec](p.streams(codec), p.maxChunk[codec], o, &temp, p.bytes(codec), sl.stream)
                                 : a->tempSize5[codec] ? a->tempSize5[codec](p.streams(codec), p.maxChunk[codec], o, &temp, p.bytes(codec)) : -1;
                    if(tr) return tr;
                    if(counted && codec == Zstd && temp){
                        if(oneChunk != p.maxChunk[Zstd]){
                            const int one = a->tempSize6[Zstd] ? a->tempSize6[Zstd](1, p.maxChunk[Zstd], o, &oneNamed, p.maxChunk[Zstd], sl.stream)
                                                               : a->tempSize5[Zstd](1, p.maxChunk[Zstd], o, &oneNamed, p.maxChunk[Zstd]);
                            if(one) return one;
                            oneChunk = p.maxChunk[Zstd];
                        }
                        uint64_t behind = 0;
                        const uint64_t planned = countedTemp(temp, needPerByte.of(p.total[Zstd], p.cutRoom), oneNamed, behind);
                        if(p.endMark) p.endMark += behind - p.behind;
                        p.decoded += behind - p.behind;
                        p.behind = behind;
                        p.tempNamed = temp;
                        temp = (size_t)planned;
                    }
                    p.tempNeed[codec] = temp;
                    p.tempAsked[codec] = true;
                }
                most = std::max<size_t>({most, p.tempNeed[codec], 16});
            }
            return 0;
        };
        auto tempOf = [&](Part &p, const Slot &sl) -> size_t {
            size_t most = 0;
            const int tr = tempAsk(p, sl, most);
            if(tr) throw GpuFail("nvCOMP could not size its temporary memory (status "+std::to_string(tr)+")");
            return most;
        };
        // (the statuses' buffer of part p: every unit the GPU decodes counted)
        auto workOf = [&](const Part &p) -> size_t { return (size_t)workNeed(p); };
        // (what part p needs of a slot's four buffers: the temporary memory first, as asking for it can make the decoded strips' buffer bigger)
        auto needsOf = [&](Part &p, const Slot &sl, size_t (&need)[4]){
            need[3] = tempOf(p, sl);
            need[0] = (size_t)p.staging;
            need[1] = (size_t)std::max<uint64_t>(p.decoded, 16);
            need[2] = workOf(p);
        };
        // (a plan of one part, or of parts one after another in a block, see waysFor: then one front there, and one part at a time)
        bool inTurn = false;
        // (with a scratch: each part's GPU buffers laid out as in a block (its lentNeed), and the most two neighbouring
        // parts need together, with the alignment at each end of a block: planNeed keeps the most of the plans made, the
        // read's needed when its parts are not cut; returns the current plan's, 0 where nvCOMP cannot size a part's)
        auto planLent = [&]() -> uint64_t {
            std::vector<LentPart> lentParts;
            bool sized = true;
            for(size_t pi = 0; pi < parts.size(); pi++){
                Part &p = parts[pi];
                size_t temp = 0;
                if(tempAsk(p, *slots[pi % 2], temp)) sized = false;
                const size_t need[4] = {(size_t)p.staging, (size_t)std::max<uint64_t>(p.decoded, 16), workOf(p), temp};
                p.lent = lentPart(need);
                p.lentNeed = p.lent.front + p.lent.rest;
                lentParts.push_back(p.lent);
            }
            const uint64_t most = lentBlock(lentParts.data(), lentParts.size(), inTurn);
            planNeed = std::max(planNeed, most);
            return sized ? most : 0;
        };
        // (a read for which what counts is memory given back (given, above): what its first part takes, as planned, tells whether
        // one that lends nothing would have the room; if not, its parts are planned again for the CPU)
        if(onGiven && !parts.empty()){
            planLent();
            // (kept: that one's staging and output are its CPU route's, each of the decoded size and a quarter, and it holds them
            // where the start has to find its room)
            const Part &p = parts[0];
            const uint64_t strips = p.decoded - frontOf(p), kept = 2*grownBytes(strips, false) - std::min<uint64_t>(p.staging, strips) - strips;
            if(nvOnGivenBack(a, c, unused, nvStartNeed(c, unused[Zstd], true) + p.lentNeed + kept)){
                hostUnits(0, unused);
                plan(freeUsed);
                planNeed = 0;
            }
        }
        // (the parts of a read short of GPU memory, for a block or for what is free, cut until what need() says they take is no more than room
        // and slack: as large as they can be, but not cut below least, and no bigger than lzwPartMax where the GPU decodes only LZW. Returns
        // whether they have room)
        auto cutToRoom = [&](const uint64_t room, const uint64_t slack, const uint64_t least, const std::function<uint64_t()> &need) -> bool {
            uint64_t all = 0;
            for(const Part &p : parts) all = std::max({all, p.staging, p.decoded - p.behind - frontOf(p)});
            auto cut = [&](const uint64_t to){
                all = to;
                parts.clear();
                cutParts(0, std::min(stagingLimit, all), std::min(partMax, all));
            };
            bool lzw = false, other = false;
            for(const Planned &q : units){ lzw = lzw || q.how == GpuLzw; other = other || q.how == GpuZstd || q.how == GpuDeflate; }
            if(lzw && !other && all > lzwPartMax) cut(lzwPartMax);
            // (half: half of what the two parts in flight hold now: a part of theirs, or of a read that fits less than two of them half of
            // it all, since such a read needs as much as ever while its parts are cut to more than that)
            // (fixed: what two parts keep of it however small they are cut)
            uint64_t n = need(), staging = 0, decoded = 0, fixed = 0;
            for(const Part &p : parts){ staging += p.staging; decoded += p.decoded - p.behind - frontOf(p); fixed = std::max(fixed, p.behind + frontOf(p)); }
            fixed *= std::min<size_t>(parts.size(), 2);
            for(int i = 0; i < 8 && n > room + slack && all > least; i++){
                const uint64_t half = std::min(all, std::max(staging, decoded)/2 + 1);
                const double share = (double)(room - std::min(room, fixed))/(double)std::max<uint64_t>(n - std::min(n, fixed), 1);
                cut(std::max<uint64_t>(least, (uint64_t)((double)half*std::min(0.95, share))));
                n = need();
            }
            return n <= room + slack;
        };
        // (its parts cut so that two of them fit the block: see GpuTiffScratch's point 14)
        if(fill && !limitSet){
            planNeed = 0;
            cutToRoom(lent.room(), 8192, std::min<uint64_t>((uint64_t)8 << 20, std::max<uint64_t>(1, partMax/4)), planLent);
        }
        // The pinned buffer that every part with GPU buffers goes through in a read short of GPU memory, in pieces where the part is bigger
        // (see send); null: each part has its slot's own, made as big as the part. For a read that fills a block it is the one that the
        // call which told that the read is short has made, see pinAsShort: so a read that borrows makes no pinned buffer
        Slot* window = nullptr;
        // (the most bytes a strip has in a part's staging, with 64 to begin its piece at)
        auto oneStrip = [&](){
            uint64_t most = 0;
            for(const Planned &q : units) most = std::max(most, q.how == GpuZstd || q.how == GpuDeflate || q.how == GpuLzw ? q.stored : q.decoded);
            return most + 64;
        };
        // (the least that a part can be cut to, as cutParts counts: its biggest strip, which is most often its decoded bytes)
        auto oneUnit = [&](){
            uint64_t most = 0;
            for(const Planned &q : units) most = std::max({most, q.stored, q.decoded});
            return most + 64;
        };
        if(fill && !c.cannotTell.load() && slots[0]->hostBytes >= oneStrip()){
            window = slots[0];
            // (let go as the read ends where the read of a caller that lends nothing, decoding on the CPU, lets it go: see freeOrKeep)
            hostRoute = window->hostGrown;
        }
        // (as that read was told, also where the driver refused its pinned buffers)
        if(fill && told.c == &c){
            hostRoute = told.decodes;
            hostKeep = told.keep;
            keepSet = true;
        }
        // (the look at the strips, for the count: whether there is an estimate, of strips that are not stored almost as they are. toAsk: for the forecast,
        // also with an nvCOMP whose need is not known)
        auto lookAtStrips = [&](const bool toAsk) -> bool {
            uint64_t n = 0, all = 0, cut = 0;
            for(const Part &p : parts){
                if(p.nGpu[Deflate] || p.nGpu[LzwKind]) return false;
                n += p.nGpu[Zstd];
                all += p.total[Zstd];
                cut += p.cutRoom;
            }
            const uint32_t version = n ? zstdCountVersion(a) : 0;
            if(!n || (!version && !toAsk)) return false;
            const StorageSeen::Share share(lending.storage);
            looked = true;
            return zstdNeedPerByte(units, n, rs.size(), version, hs, cut > 0, needPerByte, seen) && version && needPerByte.of(all, cut) >= 0.05*(double)all;
        };
        // (whether one of those that the host decodes, 8 at most looked at, is not in the page cache: the look at the strips, for the count and before a lender
        // is asked, is at those that the GPU decodes)
        auto tailsCold = [&]() -> bool {
            if(!onHost || testHook("countcold", 2)) return onHost > 0;
            if(testHook("countcold", 1)) return false;
            std::vector<const Planned*> tails;
            for(const Planned &q : units) if(q.was != Raw) tails.push_back(&q);
            const size_t n = tails.size(), looks = std::min<size_t>(n, 8);
            bool cold = false;
            double took = 0;
            uint8_t head[16];
            for(size_t i = 0; i < looks && !cold; i++){
                const Planned &q = *tails[(2*i + 1)*n/(2*looks)];
                TIFF* const tif = hs.get(0, q.read);
                const auto t0 = std::chrono::steady_clock::now();
                cold = !tif || pageCold(tif, q.at) || !readAt(tif, q.at, head, (size_t)std::min<uint64_t>(q.stored, sizeof head));
                // (as the look at the others tells it, see zstdNeedOf)
                took += secondsSince(t0);
                cold = cold || took > (i ? 0.3e-3 : 0.1e-3);
            }
            return cold;
        };
        // (a read whose short last strips the host decodes: counted, as the GPU's way with them is below, so that it holds no more than that)
        if(onHost && lookAtStrips(false)){
            counted = true;
            plan(plannedFor);
        }
        // (short last strips whose room of a whole one makes nvCOMP name 256 MiB more for a part than the image's rows would: planned by the count too, with
        // plenty of memory as without, but for a cold file. Every read of the file is, before its parts are held against the slots' buffers: those that
        // the last one made and left are as big as its count, not as what nvCOMP names)
        {
            const uint64_t over = (uint64_t)256 << 20;
            Part* most = nullptr;
            for(Part &p : parts) if(p.cutOver > (most ? most->cutOver : over/4)) most = &p;
            size_t named = 0, rows = 0;
            const NvcompOpts o{};
            if(most && !scratch && !limitSet && !tempAsk(*most, *slots[0], named) &&
               !(a->tempSize6[Zstd] ? a->tempSize6[Zstd](most->nGpu[Zstd], most->maxChunk[Zstd], o, &rows, most->total[Zstd] - most->cutOver, slots[0]->stream)
                                    : a->tempSize5[Zstd](most->nGpu[Zstd], most->maxChunk[Zstd], o, &rows, most->total[Zstd] - most->cutOver)) &&
               named >= rows + over && lookAtStrips(false)){
                counted = true;
                plan(plannedFor);
            }
        }
        auto fitsSlot = [&](Part &p, const Slot &sl){
            size_t most = 0;
            return !(counted && tempAsk(p, sl, most)) && partFits(a, p, sl);
        };
        // (whether the free memory cut the parts below what plenty of it gives: strips stored as they are stay as cut, as several parts overlap their
        // reading and copying)
        auto cutShort = [&](){ return !scratch && !limitSet && parts.size() > 1 && partMax < limitFor(c.memTotal.load()); };
        auto cutByFree = [&](){ return codecUnits && cutShort(); };
        // (check asked of the parts q, of which only begin and end are set, measured only)
        auto ifParts = [&](std::vector<Part> &q, const std::function<bool()> &check){
            for(Part &p : q){
                for(size_t i = p.begin; i < p.end; i++){
                    const Planned &u = units[i];
                    const int codec = u.how == GpuZstd ? Zstd : u.how == GpuDeflate ? Deflate : u.how == GpuLzw ? LzwKind : -1;
                    p.staging += codec < 0 ? u.decoded : u.stored;
                    if(codec < 0) continue;
                    p.decoded += u.decoded + (codec == LzwKind ? 0 : markBytes);
                    p.nGpu[codec]++;
                    p.maxChunk[codec] = std::max(p.maxChunk[codec], u.decoded);
                    p.total[codec] += u.decoded;
                    if(codec == Zstd && u.least < u.decoded){ p.cutRoom += u.decoded; p.cutOver += u.decoded - u.least; }
                }
                p.decoded += frontOf(p);
                if(p.nGpu[Zstd] + p.nGpu[Deflate]){ p.endMark = p.decoded/16*16 + endGap; p.decoded = p.endMark + markBytes; }
            }
            parts.swap(q);
            const bool may = check();
            parts.swap(q);
            return may;
        };
        // (and of the parts of at most most bytes, at most atMost of them: see plentyMayDo)
        auto ifCut = [&](const uint64_t most, const uint64_t stagingMost, const size_t atMost, const std::function<bool()> &check){
            std::vector<Part> q;
            cutInto(q, 0, stagingMost, most);
            return q.size() <= atMost && ifParts(q, check);
        };
        // (whether the parts of plenty may do, by the check given, which looks at parts: asked of them cut and measured only, not laid out, in place of the
        // plan's, which stay as they are. Measured, they stage and decode no more than laid out, so what fails then would fail with the plan too. A
        // plan goes over all the strips several times: one in vain and the old one again took 0.55 ms of a read of 32,768 strips in 10 ms.
        // Not even cut where the first of them, as long as it is at least, takes more than room bytes beside its slot's buffers)
        auto plentyMayDo = [&](const uint64_t room, const std::function<bool()> &check){
            const uint64_t most = limitFor(c.memTotal.load()), stagingMost = stagingFor(most);
            const uint64_t cut = std::min(most, stagingMost), less = unitMost + 64*(units.size() + 1);
            if(std::min(codecBytes, cut > less ? cut - less : 0) > slots[0]->compBytes + slots[0]->decBytes + room) return false;
            return ifCut(most, stagingMost, parts.size() - 1, check);
        };
        // (whether every part fits the buffers of its slot as they are)
        auto allFit = [&](){
            for(size_t pi = 0; pi < parts.size(); pi++) if(!fitsSlot(parts[pi], *slots[pi % 2])) return false;
            return true;
        };
        // (halves: two even parts in place of one or two uneven ones, where an eighth of the free memory left beside the read's own buffers is less than its
        // biggest part, so that the next read of the same files would be cut. That one took the first one's parts again, from its buffers, and with one part, or
        // one and a scrap, nothing runs beside the first part's reading and upload. Two halves take at most 8 MiB more memory. Each holds the least of its codec and 4 strips for each
        // multiprocessor at least. With more memory free than that every read stays as it was, but for a later one that finds buffers held, of whatever reads,
        // that take its halves, where the free memory would cut it or they do not take its bigger part: it goes in them, in place of making others. halfMost: half of what is staged or decoded, with the 64 bytes that cutInto counts for each strip,
        // and the strip that is cut at. LZW reads with room whose parts have a limit of their own do not come here)
        // (the CPUs asked only by a read that needs them: not by one that reads as the ones before it)
        const auto zstdThreads = [&]{ return std::min(threads, (int)testHookNumber("halfcpus", omp_get_num_procs())) >= zstdHalfThreads; };
        bool mayHalve = !scratch && !limitSet && !byRows && codecUnits >= 8*(uint64_t)std::max(1, c.sms);
        bool zstd = false, lzw = false;
        uint64_t stagedAll = 0, decodedAll = 0;
        if(mayHalve) for(const Planned &q : units){
            const int codec = q.how == GpuZstd ? Zstd : q.how == GpuDeflate ? Deflate : q.how == GpuLzw ? LzwKind : -1;
            stagedAll += (codec < 0 ? q.decoded : q.stored) + 64;
            if(codec < 0) continue;
            decodedAll += q.decoded + 64;
            zstd = zstd || codec == Zstd;
            lzw = lzw || codec == LzwKind;
            mayHalve = mayHalve && (codec == Zstd || (halfLeast[codec] && codecBytes >= 2*halfLeast[codec]));
        }
        const uint64_t halfMost = (std::max(stagedAll, decodedAll) + 1)/2 + unitMost + 64;
        mayHalve = mayHalve && halfMost <= limitFor(c.memTotal.load());
        if(mayHalve){
            std::vector<Part> q;
            const uint64_t most = limitFor(c.memTotal.load());
            cutInto(q, 0, stagingFor(most), most);
            uint64_t rest = 0;
            if(q.size() == 2) for(size_t i = q[1].begin; i < q[1].end; i++) if(units[i].how != Raw && units[i].how != Host) rest += units[i].decoded;
            mayHalve = q.size() == 1 || (q.size() == 2 && rest < halfRest);
            if(mayHalve && zstd){
                const uint64_t least = zstdHalfLeast(c.cc);
                mayHalve = (rest >= zstdHalfRest || (least && codecBytes >= 2*least)) && zstdThreads();
            }
        }
        // (a later read: the halves where the buffers held take them, and the free memory would cut it or they do not take its parts. Three parts or more that fill the GPU by themselves, see
        // readPartLimit, and fit the buffers stay: of deflate, 3 of 87 MiB took less time than 2 of 128. Not of zstd,
        // whose halves took less time than 3 to 6 parts)
        // (kept: a read in a block goes in the parts of the plan so far, more of them than the ones that a read with no block may choose below, and two that go
        // side by side take more: told too, or a block of what was told would not hold them)
        if(kept) planLent();
        bool halved = false;
        if(!cold && mayHalve && partMax != halfMost && slots[0]->decBytes + slots[1]->decBytes >= codecBytes && !(cutByFree() ? !zstd && parts.size() > 2 && partMax*codecUnits >= 4*(uint64_t)std::max(1, c.sms)*codecBytes && allFit() : allFit()) &&
           ifCut(halfMost, stagingFor(halfMost), 2, allFit)){
            const uint64_t was = plannedFor;
            plan(8*halfMost);
            halved = parts.size() == 2 && allFit();
            if(!halved) plan(was);
        }
        // (a later read whose parts the free memory cut, by the buffers that the slots hold, the pinned ones too: nothing is asked for, made or let go of for it.
        // fills: each part has the strips that fill the GPU by itself, 4 for each multiprocessor as in readPartLimit, or nothing is decoded there. Then the parts as cut are
        // the fast ones: one is staged and uploaded while the other is decoded, which in the one or two parts of plenty, below, happens never or once. Not zstd's with
        // zstdHalfThreads or more, which stage a part sooner than the GPU decodes it, nor deflate's on compute capability 10.0, where it takes as long in any parts.
        // Fewer strips than that take as long as if they filled the GPU, so in few parts: two for LZW, as few as there can be for the others.
        // By the second and third reads of 42 programs, ms before and after, RTX 6000 Ada: LZW in strips of 1,024 rows 2594 and 2246, deflate in such strips 6710 and 5212; in
        // strips of 32 rows LZW 2621 and 2263, zstd 4094 and 3644. With the short last strips
        // on the host and the small frames, all of those reads take 0.81 of the time before the three on a B200, and with 1,300 rows a slice 0.91 on an RTX 6000 Ada)
        auto allHeld = [&](){
            for(size_t pi = 0; pi < parts.size(); pi++) if(parts[pi].staging > slots[pi % 2]->hostBytes) return false;
            return allFit();
        };
        // (where the buffers do not take them, or a few big strips would go in fewer: at most atMost parts, each as big as its slot's buffers take, or as most where
        // that is less. Not where a slot would get less than a quarter of a part, beside which next to nothing runs)
        auto cutBySlots = [&](const uint64_t most, const size_t atMost){
            const uint64_t beside = 3*endGap + units.size()*(sizeof(Unit) + 5*8 + 2*markBytes);
            const double temp = parts[0].total[Zstd] ? (double)tempOf(parts[0], *slots[0])/(double)parts[0].total[Zstd] : 0;
            uint64_t staged[2], decoded[2];
            for(int k = 0; k < 2; k++){
                staged[k] = std::min(slots[k]->compBytes, slots[k]->hostBytes);
                decoded[k] = temp > 0 ? std::min<uint64_t>(slots[k]->decBytes, (uint64_t)((double)slots[k]->tempBytes/temp)) : slots[k]->decBytes;
                for(uint64_t* const b : {&staged[k], &decoded[k]}) *b = std::min(most, *b - std::min(*b, beside));
                if((codecUnits ? decoded[k] : staged[k]) < partMax/4) return false;
            }
            std::vector<Part> q(1);
            std::vector<size_t> ends;
            uint64_t st = 0, de = 0;
            for(size_t i = 0; i < units.size(); i++){
                const Planned &u = units[i];
                const bool gpu = u.how != Raw && u.how != Host;
                const uint64_t sb = (gpu ? u.stored : u.decoded) + 64, db = gpu ? u.decoded + 64 : 0;
                const size_t k = ends.size() % 2;
                if(i > q.back().begin && (st + sb > staged[k] || de + db > decoded[k])){
                    q.back().end = i;
                    ends.push_back(i);
                    if(ends.size() >= atMost) return false;
                    q.emplace_back();
                    q.back().begin = i;
                    st = de = 0;
                }
                st += sb;
                de += db;
            }
            q.back().end = units.size();
            ends.push_back(units.size());
            if(!ifParts(q, allHeld)) return false;
            const uint64_t was = plannedFor;
            plan(8*std::max({partMax, staged[0], staged[1], decoded[0], decoded[1]}), &ends);
            if(allHeld()) return true;
            plan(was);
            return false;
        };
        // (nvCOMP's temporary memory in slot from in place of the decoded strips' buffer in slot to, or that changed back: slotsHeld follows, so that nothing counts as made.
        // A buffer with room around it stays where it is, as the library looks for those among the slots' buffers of decoded strips: false)
        auto change = [&](const int from, const int to){
            if(slots[from]->tempBytes <= slots[to]->decBytes || roomOf(c, slots[to]->dec).own) return false;
            tempForDecoded(c, *slots[from], *slots[to]);
            std::swap(slotsHeld[from][3], slotsHeld[to][1]);
            std::swap(slotsBytes[from][3], slotsBytes[to][1]);
            moved[nMoved][0] = from;
            moved[nMoved++][1] = to;
            return true;
        };
        auto changeBack = [&](){
            while(nMoved){
                const int from = moved[--nMoved][0], to = moved[nMoved][1];
                tempForDecoded(c, *slots[from], *slots[to]);
                std::swap(slotsHeld[from][3], slotsHeld[to][1]);
                std::swap(slotsBytes[from][3], slotsBytes[to][1]);
            }
        };
        // (whether the slots' buffers hold the parts once the biggest temporary memory is in place of the smallest buffer of decoded strips. As they were after it.
        // Not for two parts of which the second is less than a quarter of the first, beside which next to nothing runs)
        const int from = slots[1]->tempBytes > slots[0]->tempBytes, to = slots[1]->decBytes < slots[0]->decBytes;
        auto heldWithTemp = [&](){
            const bool all = !(parts.size() == 2 && 4*parts[1].staging < parts[0].staging) && change(from, to) && allHeld();
            changeBack();
            return all;
        };
        // (whether they hold two parts or more of deflate strips alone, which need a few MiB of temporary memory, once each slot's is in place of its smaller buffer of
        // decoded strips. They stay so if they do)
        auto deflateWithTemp = [&](){
            uint64_t n[NKinds] = {0, 0, 0};
            for(const Part &p : parts) for(int k = 0; k < NKinds; k++) n[k] += p.nGpu[k];
            if(parts.size() < 2 || !n[Deflate] || n[Zstd] || n[LzwKind]) return false;
            for(int k = 0; k < 2; k++) change(k, k);
            if(nMoved && allHeld()) return true;
            changeBack();
            return false;
        };
        bool byHeld = false, fewest = false, lzwFills = false;
        if(!halved && !cold && cutShort()){
            uint64_t n[NKinds] = {0, 0, 0};
            for(const Part &p : parts) for(int k = 0; k < NKinds; k++) n[k] += p.nGpu[k];
            const bool fills = partMax*(n[Zstd] + n[Deflate] + n[LzwKind]) >= 4*(uint64_t)std::max(1, c.sms)*codecBytes;
            fewest = !fills && (n[Zstd] || n[Deflate]);
            lzwFills = fills && !n[Zstd] && !n[Deflate];
            if(fills && !(n[Zstd] && zstdThreads()) && !(n[Deflate] && c.cc >= 100)) byHeld = allHeld() || cutBySlots(partMax, 2*parts.size());
            else if(!fills && !fewest) byHeld = (parts.size() == 2 && allHeld()) || cutBySlots(limitFor(c.memTotal.load()), parts.size() - allHeld());
        }
        // (parts cut so though the slots' buffers, from a read before, hold those of plenty: those then, if every one of them fits its slot's
        // GPU buffers as they are now. No GPU memory is asked for, made or freed for it. Cut, such reads let a bigger buffer go for two small ones,
        // for good. The pinned buffers are not looked at, on purpose: one that was let go is made again, as in any read whose GPU buffers fit;
        // with parts as cut for want of it the read came to the same one part, and asked for the free memory once more)
        if(!byHeld && !halved && !cold && cutByFree() && slots[0]->decBytes >= partMax){
            const uint64_t was = plannedFor;
            const size_t n = parts.size();
            auto fit = [&](){
                bool fits = parts.size() < n;
                for(size_t pi = 0; pi < parts.size() && fits; pi++) fits = fitsSlot(parts[pi], *slots[pi % 2]);
                return fits;
            };
            if(plentyMayDo(0, fit)){
                const bool byTemp = lzwFills && heldWithTemp();
                plan(c.memTotal.load());
                if(!fit()) plan(was);
                // (LZW strips alone, which need no temporary memory: where that makes up for what the second slot has not, the parts as cut after all. In those of
                // plenty one slot had them all, or all but a few strips, and next to nothing was read from the file while the GPU decoded)
                else if(byTemp){
                    plan(was);
                    change(from, to);
                }
            }
        }
        // (big zstd and deflate strips that the parts of plenty have no room for)
        if(fewest && cutShort()) cutBySlots(limitFor(c.memTotal.load()), parts.size() - allHeld());
        // (cut by the image's rows but too big for the slots' buffers: as cut by the room where those fit, for which nothing is made or let go. Not deflate's where the
        // buffers that a zstd read left take them with nvCOMP's temporary memory for the decoded strips: fewer of them, as many as with nothing held)
        if(!cold && byRows){
            if(!allFit() && !deflateWithTemp()){
                byRows = false;
                plan(plannedFor);
                if(!allFit()){ byRows = true; plan(plannedFor); }
            }
        }
        // (whether every part fits the buffers of the slot it goes to, before any part's work is queued: if one does not,
        // the read asks the free memory now, and plans its parts again from it. With a scratch, a read whose lent block
        // holds its plan and whose slots' pinned buffers hold its staging fits too: it asks nothing and allocates nothing)
        if(!cold && !scratch)
            for(size_t pi = 0; pi < parts.size() && !cold; pi++) cold = !fitsSlot(parts[pi], *slots[pi % 2]);
        else if(!cold){
            bool slotsFit = true, hostFits = true;
            for(size_t pi = 0; pi < parts.size(); pi++){
                hostFits = hostFits && (window || parts[pi].staging <= slots[pi % 2]->hostBytes);
                slotsFit = slotsFit && fitsSlot(parts[pi], *slots[pi % 2]);
            }
            const uint64_t need = planLent();
            cold = !hostFits || (!slotsFit && !(lent.has() && need && need <= lent.room()));
        }
        const uint64_t was = partMax;
        // (whether the read would start nvCOMP by the smaller count, see SmallerStart below: of the codecs in late, those that have not started or
        // count as if they had not, the GPU decodes its strips sooner than its CPUs)
        auto worthStart = [&](const bool (&late)[NCodecs]){
            uint64_t n[NCodecs] = {0, 0}, b[NCodecs] = {0, 0};
            for(const Planned &q : units) if(q.how == GpuZstd || q.how == GpuDeflate){ n[q.how == GpuZstd ? Zstd : Deflate]++; b[q.how == GpuZstd ? Zstd : Deflate] += q.least; }
            for(const int k : {Zstd, Deflate})
                if(n[k] && late[k] && !partWorth(k, (double)n[k], std::min((double)b[k], 131072*startStripStreams(c.cc)*(double)n[k]), std::min(threads, omp_get_num_procs()))) return false;
            return true;
        };
        // (after a start that the count in full would not have made, the slots hold buffers that the reads after it would not have found: one that fits
        // them asks, too, unless it would start nvCOMP itself, and without them, as if that start had not been made. Kept where another call may
        // use the library's memory: then they count as room. Not with CPPTIFF_GPU_STRICT, where the CPU is no answer: such a read counts none of this)
        if(!cold && !strict && !scratch && !limitSet && (c.startMark[Zstd].load() || c.startMark[Deflate].load())){
            bool marked[NCodecs] = {false, false};
            for(const Part &p : parts) for(const int k : {Zstd, Deflate}) marked[k] = marked[k] || (p.nGpu[k] && c.startMark[k].load());
            if((marked[Zstd] || marked[Deflate]) && !(parts.size() == 1 && worthStart(marked))){
                cold = askedNow = true;
                const bool goes = freesNow(c);
                uint64_t f = 0;
                if(goes){
                    dropDevice(*slots[0], laterDev);
                    dropDevice(*slots[1], laterDev);
                }
                {
                    const Lending::Making making(lending);
                    if(goes){
                        freedIdle = makeRoom(a, c, laterDev, laterHost);
                        memChanged = true;
                    }
                    f = foundFree ? foundFree : askFreeMemory(a, c);
                }
                noteFree(f);
                if(goes && f && limitFor(planFor(f)) != partMax) plan(planFor(f));
            }
        }
        // (nvCOMP started only so that reads can borrow: judged as if it had not, which counts its start, whatever the slots hold)
        const bool onTrial = !scratch && needs[Zstd] && startedToLend(c);
        cold = cold || onTrial;
        // (this read would have started nvCOMP with CPPTIFF_GPU_LEND=0: the trial is over, and what that start decoded its first frames in goes as this read ends, so that the program has as
        // much free as with 0. Not before: a free waits for the program's work, as nvCOMP's start does, and no read before this one would have done either)
        const auto trialOver = [&](){
            c.lend.onTrial.store(false);
            const CUdeviceptr w = c.startWork.exchange(0);
            if(!w) return;
            laterDev.push_back((uint64_t)w);
            if(!c.startMark[Zstd].load()) return;
            c.startMark[Zstd].fetch_add(startWorkBytes);
            c.startMarkUntil[Zstd].fetch_add(startWorkBytes);
        };
        if(cold){
            askAgain();
            if(kept && partMax != was) planLent();
        }
        // What a read with no scratch asks of the GPU's memory. want: what its parts as planned, two in flight, need beside the
        // slots' buffers; grown: the same as reservePart makes them at ease, a quarter bigger, with those that a later part outgrows, which stay until
        // the read ends; held: what the slots' hold; one: what the biggest part needs; all: its decoded bytes
        // (most: what the biggest of each slot's parts needs of each buffer)
        struct Room { uint64_t want = 0, grown = 0, held = 0, one = 0, all = 0, most[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}}; };
        auto roomFor = [&](){
            Room q;
            auto pages = [](const uint64_t b){ return b < ((uint64_t)1 << 20) ? b : alignUp(b, (uint64_t)2 << 20); };
            for(size_t k = 0; k < 2; k++){
                const uint64_t has[4] = {slots[k]->compBytes, slots[k]->decBytes, slots[k]->workBytes, slots[k]->tempBytes};
                uint64_t (&most)[4] = q.most[k], sum = 0, made[4] = {has[0], has[1], has[2], has[3]};
                for(size_t pi = k; pi < parts.size(); pi += 2){
                    Part &p = parts[pi];
                    size_t need[4];
                    needsOf(p, *slots[k], need);
                    for(int i = 0; i < 4; i++){
                        most[i] = std::max<uint64_t>(most[i], need[i]);
                        if(need[i] <= made[i]) continue;
                        made[i] = grownBytes((size_t)need[i], false);
                        q.grown += pages(made[i]);
                    }
                    q.all = std::max(q.all, p.decoded - p.behind - frontOf(p));
                }
                for(int i = 0; i < 4; i++){
                    q.held += pages(has[i]);
                    sum += pages(most[i]);
                    if(most[i] > has[i]) q.want += pages(most[i]);
                }
                q.one = std::max(q.one, sum);
            }
            return q;
        };
        // (what the parts take of the free memory. With two in flight also what the driver may keep of it, see roomSpare, at most an eighth of what
        // they want: a read that counts as having room must be given it, or it goes on one part at a time. Not for a read of one part, which one
        // refused buffer costs no more than being short does)
        auto takes = [&](const Room &q){ return q.want + (parts.size() > 1 ? std::min<uint64_t>(roomSpare, q.want/8) : 0); };
        // (slotMost: where the buffers of two parts at a time are made of the bytes asked, what the biggest of the slot's parts needs, made at once:
        // a part a few bytes bigger than the slot's first would make others beside them, for which there is no room)
        uint64_t slotMost[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        Room room;
        uint64_t start = 0;
        // (the free memory that a read which would start nvCOMP found once its stream was made, less than it was planned by: what the reads after it go by, see below)
        uint64_t lookedAgain = 0;
        // The strips from a part on go to the CPU, by one of three ways (toHostDecode, toPinned, or from the start of the read). Where that is because a codec of theirs
        // has not started here (codecUnstarted, asked before they go), and only there, what the caller is told is taken back in this one place: no block gives the
        // start its memory, so needed counts the CPU's way from here on, and startShort is said (forStart: the start was short of memory, it did not fail for good):
        // GpuTiffScratch's points 10 and 11. A read with no block says for how long the next ones like it need not look, see nvKeptFor
        auto codecUnstarted = [&](const size_t from) -> bool {
            const bool zstd = c.nvZstd.load() != NvStarted, deflate = c.nvDeflate.load() != NvStarted;
            for(size_t i = from; (zstd || deflate) && i < units.size(); i++) if((zstd && units[i].how == GpuZstd) || (deflate && units[i].how == GpuDeflate)) return true;
            return false;
        };
        auto toldOnHost = [&](const bool unstarted, const bool forStart){
            if(unstarted){
                startShortAny = startShortAny || forStart;
                planNeed = 0;
                lent.restart();
                if(kept && forStart && !strict && !othersUnderWay(c)) nvKeptFor(c, 1.0, gpuOut, foundFree ? foundFree : limitSet ? freeMemoryLast(c) : lookedAgain ? std::min(lookedAgain, freeUsed) : freeUsed);
            }
            if(scratch || kept) planLent();
        };
        // (nvCOMP's start by the smaller count, for a read that goes whole and that the GPU decodes sooner than its CPUs. full: the count in full, what
        // every other counts. After a start that the count in full would not have made, the reads after it count what is missing to it (startMark), as if
        // nvCOMP had not started, but for those that would start it by the smaller count themselves: late, by codec, not started or counted so)
        SmallerStart small;
        uint64_t full = 0;
        bool late[NCodecs] = {unused[Zstd], unused[Deflate]};
        // (noted by each read that goes whole while a mark stands, which may ask nothing itself; looked at by those that ask. Not after a start only so that reads can
        // borrow: every read is judged by itself then, see onTrial)
        if(!scratch && !limitSet && parts.size() == 1) for(const int k : {Zstd, Deflate})
            if(parts[0].nGpu[k] && c.startMark[k].load(std::memory_order_relaxed) && !(onTrial && k == Zstd)) c.startMarkLeast[k].store(std::min(c.startMarkLeast[k].load(), roomFor().one));
        if(cold && !scratch && freeUsed){
            // (start: what nvCOMP's first use here, by this read, must find free beside the parts)
            bool z = false, d = false;
            for(const Part &p : parts){ z = z || p.nGpu[Zstd]; d = d || p.nGpu[Deflate]; }
            full = nvStartExtra(c, z, d);
            if(onTrial) full = std::max(full, c.startMark[Zstd].load());
            room = roomFor();
            uint64_t mark = 0;
            for(const int k : {Zstd, Deflate}) if(!strict && (k == Zstd ? z : d)){
                const uint64_t was = c.startMark[k].load();
                if(was && !(onTrial && k == Zstd) && freeUsed + room.held >= std::min(c.startMarkUntil[k].load(), c.startMarkLeast[k].load() + was)) c.startMark[k].store(0);
                else if(was){ mark = std::max(mark, was); late[k] = true; }
            }
            // (asked only near what the count in full needs: with more free nothing changes. Nor where modules load eagerly, where the smaller count isn't tried)
            const bool near = room.grown + std::max(full, mark) + 2*roomSpare > freeUsed;
            if(near && !c.eager && (full || mark) && parts.size() == 1) small.on = worthStart(late);
            auto count = [&](){ return std::max<uint64_t>(nvStartExtra(c, z, d), !small.on ? mark : onTrial ? smallerMark(c) : 0); };
            start = count();
            // (the free memory was asked before this call made its slots' streams, the first of which takes a page of it on some GPUs: asked once more by
            // such a call, only near what the start needs. Else the start would find less than was planned, and the read go by the CPU with more
            // memory free than one that starts it)
            uint64_t asked = freeUsed;   // (by the figure asked first, or since the library's own memory went)
            if(madeStream && small.on && !foundFree && room.grown + start + 2*roomSpare > freeUsed){
                uint64_t f = 0;
                { const Lending::Making making(lending); f = askFreeMemory(a, c); }
                if(f) noteFree(f);
                lookedAgain = f;
            }
            // (what the library itself keeps is room too: where the parts have none beside it, it goes first, when no other call is
            // under way, whose slots keep theirs)
            auto ownGoes = [&](){
                if(!(takes(room) + start > freeUsed && freesNow(c) && (room.held || (!foundFree && holdsIdle(c))))) return;
                dropDevice(*slots[0], laterDev);
                dropDevice(*slots[1], laterDev);
                {
                    const Lending::Making making(lending);
                    freedIdle = makeRoom(a, c, laterDev, laterHost);
                    memChanged = true;
                    noteFree(foundFree ? foundFree : askFreeMemory(a, c));
                }
                asked = freeUsed;
                lookedAgain = 0;
                room = roomFor();
            };
            ownGoes();
            if(small.on && takes(room) + start > freeUsed){
                // (as without the smaller count then, by the figure asked first too)
                small.on = false;
                start = count();
                noteFree(asked);
                ownGoes();
            }
            // (with room for all of this read beside the count in full, that count would have started nvCOMP with it: the reads after it go as they always went)
            if(mark && takes(room) + std::max(full, mark) <= freeUsed) for(const int k : {Zstd, Deflate}) if(late[k]) c.startMark[k].store(0);
        }
        // (no room for parts cut by the image's rows)
        if(cold && byRows && freeUsed && takes(room) + start > freeUsed){
            byRows = false;
            plan(plannedFor);
            room = roomFor();
        }
        // (parts cut by the free memory, two of which take as much of it as those of plenty would, as where two hold the whole read: those of plenty
        // then, where they have room by the figure just asked, with what the driver may keep, also for one part. Never by a figure from before)
        if(cold && freeUsed && askedNow && room.want && cutByFree()){
            const uint64_t was = plannedFor, spare = std::min<uint64_t>(roomSpare, room.want/8);
            const size_t n = parts.size();
            const Room asCut = room;
            auto haveRoom = [&](){
                room = roomFor();
                return parts.size() < n && room.want <= asCut.want + spare && room.want + spare + start <= freeUsed;
            };
            bool taken = plentyMayDo(freeUsed, haveRoom);
            if(taken){
                plan(c.memTotal.load());
                taken = haveRoom();
                if(!taken) plan(was);
            }
            if(!taken) room = asCut;
        }
        // (a first read in halves, see above: where an eighth of what its buffers leave free is less than its biggest part. Two halves are up to four buffers
        // more, each of whole pages)
        if(cold && mayHalve && freeUsed && askedNow && !room.held && parts.size() <= 2 && takes(room) + start <= freeUsed){
            // (the biggest part as cutInto counts it, without the end mark and the room before it: with them a whole part of plenty would be above its own limit)
            uint64_t biggest = 0;
            for(const Part &p : parts){
                uint64_t all = 0;
                for(size_t i = p.begin; i < p.end; i++) if(units[i].how != Raw && units[i].how != Host) all += units[i].decoded + 64;
                biggest = std::max(biggest, all);
            }
            // (nothing left is 1: 0 is a figure not known)
            const uint64_t left = std::max<uint64_t>(1, freeUsed - std::min(freeUsed, room.grown));
            // (of deflate and LZW only where these buffers, a quarter bigger where there is room for that, hold the parts of plenty too: the next reads would take
            // those. Else the free memory cuts them, and two even buffers mostly change only where: they hold less, and 125 + 125 + 6 MiB of deflate took longer
            // than 111 + 111 + 34, cut beside bigger buffers. Just below the amount from where these hold the parts of plenty, an eighth of what halves leave can
            // be a half, and later reads would stay in halves. Those of LZW do, see halvedAgain: files that compress to 1/20 with 1,380 to 1,620 MiB free for 256 MiB
            // and 1,540 to 1,620 for 288, over a smaller range where they compress worse. Of deflate, 256 MiB with about 1,520 to 1,640 MiB free go in three parts,
            // which took 1.022 times as long as halves on an RTX 6000 Ada, 0.995 on a TITAN V and 0.972 on a B200. Not of zstd, whose two halves took less time than
            // the 5 parts of 64 MiB that such later reads went in)
            const bool quarter = room.grown + roomSpare + start <= freeUsed;
            auto holdPlenty = [&](){
                for(size_t pi = 0; pi < parts.size(); pi++){
                    Part &p = parts[pi];
                    size_t temp = 0;
                    // (parts that may not be taken: one that nvCOMP cannot size is no reason to fail)
                    if(tempAsk(p, *slots[pi % 2], temp)) return false;
                    const size_t need[4] = {(size_t)p.staging, (size_t)std::max<uint64_t>(p.decoded, 16), workOf(p), temp};
                    for(int i = 0; i < 4; i++) if(need[i] > (quarter ? grownBytes((size_t)room.most[pi % 2][i], false) : room.most[pi % 2][i])) return false;
                }
                return true;
            };
            // (and LZW reads whose next ones would go in halves again, see above)
            const auto halvedAgain = [&](){ return lzw && (limitFor(left) >= halfMost || limitFor(left)*codecUnits < 4*(uint64_t)std::max(1, c.sms)*codecBytes); };
            const uint64_t most = limitFor(c.memTotal.load());
            if(biggest > halfMost && limitFor(left) < biggest && (zstd || halvedAgain() || ifCut(most, stagingFor(most), 2, holdPlenty))){
                const uint64_t was = plannedFor;
                const Room before = room;
                plan(8*halfMost);
                room = roomFor();
                if(parts.size() != 2 || room.want > before.want + roomSpare || takes(room) + start > freeUsed){ plan(was); room = before; }
            }
        }
        bool isShort = freeUsed && takes(room) + start > freeUsed;
        // (room for the parts, but not for the quarter that buffers made at ease have beyond them: made of the bytes asked then. The first part's
        // quarter would take the second one's room, or what the driver keeps, and the read go on one part at a time)
        if(cold && !scratch && freeUsed && !isShort && room.want && room.grown + roomSpare + start > freeUsed){
            exact = true;
            std::memcpy(slotMost, room.most, sizeof slotMost);
        }
        // (a caller that asked to be told so, GpuTiffScratch's point 13: nothing is made or queued yet. Told only where the read of a
        // caller that lends nothing leaves the library as one in a block does, see holdNothing: not where that one may start
        // nvCOMP, nor in a context where buffers were or are set aside, nor where the GPU has nothing to do: strips stored as they are,
        // or decoded by the CPU anyway, that are only copied into the output, need no GPU buffers, see toPinned)
        // (byCpu: whether a short read may go by the CPU from the start, see toPinned: where all its strips, once read or decoded there, are
        // only copied; and zstd and deflate strips of one sample a pixel in MATLAB's layout, which the kernels place over the bus: there
        // the CPU's decoding leaves the GPU to the program for long enough. Beside a training loop such reads of zstd took 0.91 to 1.05
        // of its steps' speed on two GPUs and were 4 to 7 times as fast as in small parts, where uncompressed strips took it down to
        // 0.55 and RGB's to 0.57 to 0.84)
        // (startsSmall: a read that starts nvCOMP by the smaller count, whose way by the count in full is asked for below)
        const bool startsSmall = small.on && full && !isShort;
        const bool couldCpu = (isShort || startsSmall) && std::all_of(units.begin(), units.end(), [&](const Planned &q){
            return onlyCopied(q) && (!flipXY || (q.u.samples == 1 && (q.how == GpuZstd || q.how == GpuDeflate || q.was != Raw)));
        });
        const bool byCpu = isShort && couldCpu;
        // (whether the GPU decodes parts of this share of the read faster than the CPU, see partWorth: never deflate where the CPU may. For tests,
        // CPPTIFF_GPU_TEST_FAIL=shortread:0, every part taken as worth it. lent: a part in a block the read would borrow)
        // (the read of a caller that lends always, CPPTIFF_GPU_LEND=1, with no block: whether it would be short, its buffers all made anew. It goes its way as
        // before, which makes them as it needs them, and asks only here)
        // (freeNow: the free memory then, with what the library itself lets go of)
        bool shortNow = false;
        const bool wasByRows = byRows;
        uint64_t freeNow = freeUsed;
        if(lending.atOnce && freeUsed && !fill){
            uint64_t device = 0, pinned = 0, all = 0;
            room = roomFor();
            for(const auto &most : room.most) for(const uint64_t b : most) all += b;
            if(freesNow(c)) heldBytes(c, device, pinned);
            freeNow += device;
            shortNow = all > freeNow;
        }
        // (the strips counted once: leastBlock asks many times, and a file can have a million)
        uint64_t strips[NKinds] = {0, 0, 0}, bytes[NKinds] = {0, 0, 0};
        if(isShort || shortNow || startsSmall) for(const Planned &u : units){
            const int kind = u.how == GpuZstd ? Zstd : u.how == GpuDeflate ? Deflate : u.how == GpuLzw ? LzwKind : -1;
            if(kind >= 0){ strips[kind]++; bytes[kind] += u.least; }
        }
        auto worthIn = [&](const double share, const bool lent = false){
            bool worth = testHook("shortread", 0);
            const int cpus = std::min(threads, omp_get_num_procs());
            for(int kind = 0; kind < NKinds; kind++) if(kind != Deflate || !couldCpu)
                worth = worth || partWorth(kind, (double)strips[kind]*share, (double)bytes[kind]*share, cpus, lent);
            return worth;
        };
        line.asked = cold && !scratch && freeUsed;
        line.isShort = isShort;
        line.wants = room.want + start;
        // (planned by the count from the start: what nvCOMP names is that much more)
        if((line.counted = counted)){
            uint64_t more[2] = {0, 0};
            for(size_t pi = 0; pi < parts.size(); pi++) more[pi % 2] = std::max<uint64_t>(more[pi % 2], parts[pi].tempNamed - parts[pi].tempNeed[Zstd] - parts[pi].behind);
            line.countWants = room.want;
            line.wants += more[0] + more[1];
        }
        line.freeB = freeUsed;
        line.ownParts = parts.size();
        const uint64_t has = freeUsed + room.held, avail = has > start ? has - start : 0;
        // (the least a read short of GPU memory cuts its parts to: 8 MiB, or a quarter of its limit when that is less)
        const uint64_t minPart = std::min<uint64_t>((uint64_t)8 << 20, std::max<uint64_t>(1, partMax/4));
        bool allThisWay = !scratch && !parts.empty() && testHook("shortread", 3);
        // (what of a part, as now planned, does not get less as it is cut: the room in front of and behind its strips. Left out on both sides of a share where the
        // parts are planned by the count, since it can be MiBs there)
        auto behindMost = [&](){
            uint64_t most = 0;
            for(const Part &p : parts) most = std::max(most, p.behind + (p.endMark ? endGap + markBytes : 0) + frontOf(p));
            return most;
        };
        // (how much of its biggest part has room, one in flight, with avail bytes free for the parts)
        auto roomIn = [&](const uint64_t avail){
            const uint64_t fixed = counted ? behindMost() : 0;
            return avail <= fixed ? 0 : std::min(1.0, (double)(avail - fixed)/(double)std::max<uint64_t>(room.one - std::min(room.one, fixed), 1));
        };
        // (the strips of the read's own parts, cut to what has room, one in flight; and whether the GPU decodes them sooner: counted as
        // those of a block, of whose bytes a part has half, since the same memory holds as many strips whoever lends it)
        auto shareOf = [&](const double roomed){ return codecBytes ? std::min(1.0, (double)room.all*roomed/(double)codecBytes) : 0; };
        // (the smallest part, as a share of the biggest; and whether it has room, by what the driver reports free. It refuses the last of that: a full
        // GPU still reported 0.5 to 1.6 MiB free on the four measured, and buffers take whole pages of 2 MiB. A read refused for this goes by the CPU
        // after all, in parts cut to the buffer it has, slower, but with as much pinned as one that borrows. To count those MiB here would give every
        // read with 14 to 18 MiB free, whose part of 8 MiB has room, the CPU route's two buffers of 80 MiB for its one of 7)
        auto leastShare = [&](){
            uint64_t all = 1;
            for(const Part &p : parts) all = std::max({all, p.staging, p.decoded - p.behind - frontOf(p)});
            return std::min(1.0, (double)std::max(minPart, oneUnit())/(double)all);
        };
        auto smallestFits = [&](){
            const double fixed = (double)behindMost();
            return (double)avail >= fixed + ((double)room.one - fixed)*leastShare();
        };
        auto roomFor1 = [&](){ return roomIn(avail); };
        // (startsFrom: the least free memory, the library's own buffers let go, with which the count in full would have had this read start nvCOMP, too,
        // whole, or in parts as one short of memory goes below; 0 where that much is free, and the reads after it go as they always went)
        uint64_t startsFrom = 0;
        if(startsSmall){
            // (what its smallest part needs in whole pages: its parts cut so once, and put back)
            const bool rows = byRows;
            const uint64_t staging = stagingLimit;
            parts.clear();
            byRows = false;
            cutParts(0, std::min(staging, minPart), std::min(partMax, minPart));
            const uint64_t least = roomFor().one;
            parts.clear();
            byRows = rows;
            cutParts(0, staging, partMax);
            auto inFull = [&](const uint64_t f){
                const uint64_t beside = f > full ? f - full : 0;
                return takes(room) <= beside || (least <= beside && worthIn(0.5*shareOf(roomIn(beside))));
            };
            if(!inFull(has)){
                uint64_t no = has, yes = std::max(has, takes(room) + full);
                while(yes - no > ((uint64_t)1 << 16)){ const uint64_t mid = no + (yes - no)/2; (inFull(mid) ? yes : no) = mid; }
                startsFrom = yes;
            }
        }
        // (after a start only so that reads can borrow: one that has room for it all by that count would have started nvCOMP with CPPTIFF_GPU_LEND=0, and those after it go as after
        // that start. One that starts it in small parts: where those are cut, below)
        if(onTrial && !isShort && freeUsed){
            c.startMarkUntil[Zstd].store(startsFrom);
            if(!startsFrom) c.startMark[Zstd].store(0);
            trialOver();
            c.startMarkLeast[Zstd].store(~(uint64_t)0 - c.startMark[Zstd].load());
        }
        double roomShare = roomFor1(), share = shareOf(roomShare);
        bool ownWorth = isShort && worthIn(0.5*share);
        const bool smallest = isShort && smallestFits();
        // (the read's way is settled here, by the size nvCOMP names, but for a read planned by the count from the start: see toPinned. The count then only changes how a read that goes by the GPU does so. One
        // that goes by the CPU stays as it is, to the last call of the driver: a count that gave it room took up to 1.43 times as long on the GPU)
        const bool byGpu = strict || testHook("shortread", 2) || (!allThisWay && !testHook("shortread", 1) && (!byCpu || (ownWorth && smallest)));
        // (what a kept read is told that it needs: its parts as planned by the size nvCOMP names, as those of a block are, not by the count and not
        // as its own way cuts them to the free memory. By it a caller chooses the block of the next such read, which else would be cut as small)
        if(kept && isShort) planLent();
        // (a read short by the size nvCOMP names, where zstd is all that the GPU decodes, nvCOMP has started here and is a build whose need zstdwork.h
        // counts: planned by the count from here on, where a look at some of its strips gives an estimate. isShort stays as it is. Not with an estimate
        // under a twentieth of the decoded bytes: such strips are stored almost as they are, and the CPU's way is little more than a copy)
        if(isShort && !counted && byGpu && !start && !scratch && !limitSet){
            if(lookAtStrips(false)){
                counted = line.counted = true;
                plan(plannedFor);
                room = roomFor();
                line.countWants = room.want;
                line.ownParts = parts.size();
                roomShare = roomFor1();
                share = shareOf(roomShare);
                ownWorth = ownWorth || worthIn(0.5*share);
            }
        }
        // (room for all of it by the count, two parts in flight: it goes as a read with room does, but holds nothing after, and its buffers are of the bytes
        // asked)
        const bool wholeByCount = byCountWhole = isShort && counted && takes(room) <= freeUsed;
        if(wholeByCount){
            exact = true;
            std::memcpy(slotMost, room.most, sizeof slotMost);
        }
        // (whether a block could be worth lending this read at all: where it would go to the CPU otherwise, see toPinned, only if
        // the GPU decoded the whole of it at once faster; else where bigger parts gain anything, see borrowStreams)
        const bool orCpu = byCpu && !strict && !testHook("shortread", 2);
        // (whether the GPU decodes it in the read's own memory, two parts at a time where they have room, see below: not where nvCOMP has yet to
        // start. And the streams one of the two holds: with many it borrows nothing. For tests, CPPTIFF_GPU_TEST_FAIL=shortread:0, it borrows as
        // if there were few)
        const bool twoParts = isShort && !wholeByCount && !start && codecUnits && !strips[Deflate] && !strict && !allThisWay && (ownWorth || !byCpu) &&
                              !testHook("shortread", 1) && !testHook("shortread", 2);
        double holds = 0;
        for(const int kind : {(int)Zstd, (int)LzwKind}) holds += partHolds(kind, 0.5*share*(double)strips[kind], 0.5*share*(double)bytes[kind]);
        bool few = !twoParts || testHook("shortread", 0);
        for(int kind = 0; kind < NKinds; kind++) few = few || (strips[kind] && holds < borrowsBelow(kind));
        const bool gains = isShort && !wholeByCount && (codecUnits ? few && worthIn(orCpu ? 1 : 1e9, true) && !(orCpu && testHook("shortread", 1)) : !byCpu);
        // (the least block worth lending it, its parts planned as with plenty of memory: a quarter more than it has by itself, and no
        // less than its smallest part takes in a block, its strips taken as alike; and where it would go to the CPU otherwise, one whose
        // parts, two in flight, are worth decoding on the GPU, at most one that holds all it needs. 0: none is)
        auto leastBlock = [&]() -> uint64_t {
            double part = 0;
            const uint64_t smallest = std::max(minPart, oneUnit());
            for(const Part &p : parts){
                // (what cutParts counts of it)
                uint64_t st = 1, de = 0;
                for(size_t i = p.begin; i < p.end; i++){
                    const Planned &q = units[i];
                    const bool onGpu = q.how == GpuZstd || q.how == GpuDeflate || q.how == GpuLzw;
                    st += (onGpu ? q.stored : q.decoded) + 64;
                    de += onGpu ? q.decoded + 64 : 0;
                }
                // (what a part takes whatever its size, see layOut)
                const double fixed = p.endMark ? (double)(endGap + markBytes + frontOf(p)) : 0;
                const double size = std::min(1.0, (double)smallest/(double)std::max(st, de));
                part = std::max(part, fixed + ((double)p.lentNeed - fixed)*size);
            }
            const uint64_t own = freeUsed + room.held, least = std::max(own + own/4, (uint64_t)part + 8192);
            if(!orCpu || !codecBytes) return least;
            uint64_t biggest = 0, two = 0, prev = 0;
            for(const Part &p : parts){
                const uint64_t strips = p.decoded - frontOf(p);
                biggest = std::max(biggest, strips);
                two = std::max(two, prev + strips);
                prev = strips;
            }
            // (a part's share of the read's strips in a block of planNeed bytes, which holds the two parts next to each other that take the most, and in
            // a smaller one, whose parts are cut anew to be about equal, two in flight: half of what two such parts hold, or of all where one part does)
            const double most = (double)biggest/(double)codecBytes, whole = 0.5*std::min(1.0, (double)two/(double)codecBytes);
            const uint64_t step = std::max<uint64_t>(planNeed/32, 1);
            for(uint64_t b = least; b < planNeed; b += step)
                if(worthIn(whole*(double)b/(double)planNeed, true)) return b;
            return worthIn(most, true) ? planNeed : 0;
        };
        // The pinned buffers of a read short of GPU memory, made here, before it tells its caller so: those it uses where nothing is lent,
        // of the CPU route (toPinned) or of its small parts, and nothing later in the read makes another. A read that then borrows goes on
        // with them, so that the process has as much pinned memory after it as with CPPTIFF_GPU_LEND=0, made at the same moment: the driver
        // takes pages of 2 MiB of the GPU's memory for pinned memory, about one a GiB in the whole process, and on some GPUs keeps them
        // once taken. A read that borrowed pinned 89 MB for its bigger parts where the other had 7: a request of its program that needed
        // the last 14 MiB was refused 32 requests later. "No more than the other" is not enough: with nothing free the driver takes no
        // page, so a buffer made later than the other's can cost one that the other's did not
        bool pinnedMade = false, pinnedDecodes = false, pinnedRefused = false;
        // (the smallest part's share of the biggest of its own, and whether it has room)
        // (a smaller part in place of p, which needs so much GPU memory of which so much is free: its bytes, at most half of p's; 0 where it is as small
        // as a part gets)
        auto smaller = [&](const Part &p, const uint64_t need, const uint64_t freeB) -> uint64_t {
            const uint64_t all = std::max(p.staging, p.decoded - frontOf(p));
            if(p.end - p.begin < 2 || all <= minPart) return 0;
            uint64_t cap = all/2;
            if(need && freeB && freeB < need) cap = std::min<uint64_t>(cap, (uint64_t)((double)all*(double)freeB/(double)need*0.9));
            return std::max(cap, minPart);
        };
        // The way that a read short of GPU memory goes by itself, planned before its pinned buffers are made and before a lender is asked, by what
        // cuts the parts: what a forecast is told of it is what runs if nothing is lent. By the CPU, or on the GPU in parts that have room, two at
        // a time where they are big enough. Only sized, see layParts: a read that borrows never lays them out. fits: whether its parts have room;
        // parts: how many the CPU's way has, see pinAsShort. inTwo: from the plan there is, room being what it needs; else planned once more
        struct Own { bool made = false, cpu = false, fits = true; uint64_t parts = 0; } own;
        auto planOwn = [&](const bool inTwo){
            own = Own();
            own.made = true;
            tight = exact = twoAtATime = false;
            tightCap = 0;
            std::memset(slotMost, 0, sizeof slotMost);
            const bool mayCpu = !strict && !shortNow && !testHook("shortread", 2);
            // (LZW, whose streams the GPU decodes fast enough in any part, goes by the CPU only where even the smallest part has no
            // room; strips stored as they are, or decoded by the CPU anyway, always, as the GPU has nothing to do
            // there. Where the kernels have to place the strips, in MATLAB's layout, tiles, planes or the other byte order, no read
            // does before that, but for zstd and deflate strips of one sample a pixel in MATLAB's layout (see byCpu): kernels that read
            // over the bus hold the GPU for as long as the bus takes, and slowed a program's training steps beside them more than
            // small parts on the GPU did. For tests, CPPTIFF_GPU_TEST_FAIL=shortread:0, every part
            // taken as worth it; :1, none, and every short read goes this way; :2, no read does, as those that lend or run with
            // CPPTIFF_GPU_STRICT=1; :3, every read with no scratch, short of memory or not)
            own.cpu = mayCpu && (allThisWay || testHook("shortread", 1) || (!ownWorth && byCpu));
            if(own.cpu || !(isShort || shortNow)) return;
            trying = true;
            if(!inTwo){
                plan(plannedFor);
                room = roomFor();
            }
            // (two parts at a time where two that are big enough have room beside each other, see ownStreams: one is read and copied while the other
            // is decoded. Both go through window, so that the read pins no more than one part at a time does)
            if(twoParts && inTwo){
                // (streams of 128 KiB, or its strips where those are smaller)
                const double stream = strips[Zstd] ? std::min(131072.0, (double)bytes[Zstd]/(double)strips[Zstd]) : 0;
                const uint64_t least = std::max({minPart, oneUnit(), (uint64_t)(ownStreams*stream)});
                if(cutToRoom(freeUsed - std::min(freeUsed, roomSpare), 0, least, [&](){ room = roomFor(); return room.want; }) || room.want + roomSpare/2 <= freeUsed){
                    exact = twoAtATime = true;
                    std::memcpy(slotMost, room.most, sizeof slotMost);
                    return;
                }
                plan(plannedFor);
                room = roomFor();
            }
            // (two as planned, that miss only what the driver may keep: tried so, see again)
            if(parts.size() > 1 && room.want <= freeUsed) return;
            // (else one at a time, cut as again cuts a part that finds no room, until the biggest has it. Its buffers are made at once for the most
            // that any part needs of each: none is made anew for a part a strip bigger)
            const Slot &sl = *slots[0];
            const size_t have[4] = {sl.compBytes, sl.decBytes, sl.workBytes, sl.tempBytes};
            for(;;){
                uint64_t most[4] = {0, 0, 0, 0}, biggest = 0, need = 0, big = 0;
                size_t at = 0;
                bool far = false;
                for(size_t pi = 0; pi < parts.size(); pi++){
                    size_t n[4];
                    uint64_t sum = 0;
                    needsOf(parts[pi], sl, n);
                    for(int i = 0; i < 4; i++){ most[i] = std::max<uint64_t>(most[i], n[i]); sum += n[i]; }
                    if(sum > biggest){ biggest = sum; at = pi; }
                    far = far || parts[pi].endMark;
                }
                // (need: the bytes that reserveDevice asks; big: the big buffers in the driver's pages. A small one finds room in a page that the driver
                // has already, or is refused: see again)
                for(int i = 0; i < 4; i++) if(shortNow || most[i] > have[i]){
                    const uint64_t b = i == 1 && far ? alignUp(grownBytes((size_t)most[i], true), (uint64_t)2 << 20) : grownBytes((size_t)most[i], true);
                    need += b;
                    if(b >= (uint64_t)1 << 20) big += alignUp(b, (uint64_t)2 << 20);
                }
                own.fits = std::max(need, big) <= freeNow;
                if(own.fits){
                    std::memcpy(slotMost[0], most, sizeof most);
                    tight = exact = true;
                    one = 0;
                    return;
                }
                const uint64_t cap = smaller(parts[at], need, freeNow);
                // (as before, and so would its parts be: their number says less, 9, 9 and 1 MiB are 8, 8 and 3 at a smaller one; their bytes nothing,
                // as needsOf adds the end room)
                if(!cap || (tightCap && cap >= tightCap)) break;
                tightCap = cap;
                parts.clear();
                byRows = false;
                cutParts(0, std::min(stagingLimit, cap), std::min(partMax, cap));
            }
            own.cpu = mayCpu;
        };
        // (the pinned buffer of one that decodes on the GPU: as much of the biggest part as planned as has room, one in flight, by its share, or its smallest
        // part. Also where two smaller ones go at a time, through it in turns: so that it pins as much as one with CPPTIFF_GPU_STRICT=1, whose parts go
        // one at a time. No part is cut by it: a bigger one goes through it in pieces. Reckoned from the parts as planned, before planOwn cuts them)
        uint64_t windowBytes = 0;
        auto windowShare = [&]() -> uint64_t {
            uint64_t staging = 0;
            for(const Part &p : parts) staging = std::max(staging, p.staging);
            return (uint64_t)((double)staging*std::max(roomShare, leastShare()));
        };
        // (how many parts the CPU's way has, as pinAsShort and toPinned cut them)
        auto cpuParts = [&]() -> uint64_t {
            const uint64_t cap = std::min<uint64_t>(partMax, std::max<uint64_t>(keptPinnedCap()/8*3, (uint64_t)64 << 20));
            uint64_t st = 0, n = 0;
            for(const Planned &q : units){
                if(!n || st + q.least + 64 > cap){ n++; st = 0; }
                st += q.least + 64;
            }
            return n;
        };
        auto pinAsShort = [&](){
            const Lending::Making making(lending);
            uint64_t want[2] = {0, 0};
            // (whether the CPU decodes strips of the part a buffer is made for, see Slot::hostGrown)
            bool decodes[2] = {false, false};
            const uint64_t strip = oneStrip(), unit = oneUnit();
            uint64_t staging = 0;
            // (of those that go through this buffer where a read of CPPTIFF_GPU_LEND=1 has room for two of them)
            for(size_t pi = 0; pi < parts.size(); pi += shortNow && !tight ? 2 : 1) staging = std::max(staging, parts[pi].staging);
            if(own.cpu){
                // (the parts toPinned cuts, every strip decoded: the tables of a unit, and the most that aligning it takes)
                const uint64_t cap = std::min<uint64_t>(partMax, std::max<uint64_t>(keptPinnedCap()/8*3, (uint64_t)64 << 20));
                uint64_t st = 0, bytes = 0, n = 0;
                size_t k = 0;
                bool some = false;
                auto end = [&](){
                    const uint64_t need = bytes + n*(sizeof(Unit) + 4) + 192;
                    if(need > want[k % 2]){ want[k % 2] = need; decodes[k % 2] = some; }
                    hostKeep = std::max(hostKeep, soloPinnedKeep(some, n, need, cap, keptPinnedCap()));
                    pinnedDecodes = pinnedDecodes || some;
                    k++;
                    st = bytes = n = 0;
                    some = false;
                };
                for(const Planned &q : units){
                    if(n && st + q.least + 64 > cap) end();
                    st += q.least + 64;
                    bytes += alignUp(q.least, 8);
                    n++;
                    some = some || q.how != Raw;
                }
                if(n) end();
                own.parts = k;
            }
            // (see windowShare; a read of CPPTIFF_GPU_LEND=1, whose buffers are made for each part where its lender has nothing, the biggest of its parts. At
            // least a strip and its tables, decoded: where the room is not there after all, the read goes by the CPU, down to a strip at a time, and
            // nothing may need a bigger buffer then)
            else{
                want[0] = std::max(shortNow ? staging : windowBytes, unit + sizeof(Unit) + 256);
                for(const Planned &q : units) decodes[0] = decodes[0] || (q.how == Host && q.was == Raw);
                pinnedDecodes = decodes[0];
                hostKeep = soloPinnedKeep(decodes[0], unit > soloStagingMax ? 1 : 2, want[0], soloStagingMax, keptPinnedCap());
            }
            for(int k = 0; k < 2; k++) if(want[k] > slots[k]->hostBytes){
                // (refused: with those there are, the parts cut to them, see the parts' loop)
                try{ growPinnedLater(a, slots[k]->host, slots[k]->hostBytes, (size_t)want[k], laterHost, 0, c.cannotTell.load()); }
                catch(const NoPinnedMemory&){ pinnedRefused = true; continue; }
                slots[k]->hostGrown = decodes[k];
            }
            pinnedMade = keepSet = true;
            hostRoute = pinnedDecodes;
            if(slots[0]->hostBytes >= strip) window = slots[0];
        };
        if(((isShort && !wholeByCount) || allThisWay) && !start && !c.cannotTell.load()){
            const auto tp = std::chrono::steady_clock::now();
            windowBytes = windowShare();
            planOwn(true);
            pinAsShort();
            // (no buffer that two parts could go through: one at a time)
            if(!window && twoAtATime) planOwn(false);
            if(tell) tell->pinning = secondsSince(tp);
        }
        // (nor does a read ask whose pinned buffers were refused, or whose first holds no strip as big as its biggest: it would make others in
        // a block than by itself. It goes on as one with no scratch)
        if(tell && gains && window && !pinnedRefused && !unused[Zstd] && !unused[Deflate] && !c.hadLost.load() && !c.cannotTell.load()){
            const uint64_t was = plannedFor;
            // (a block is planned by the size nvCOMP names)
            const bool byCount = counted;
            counted = trying = false;
            plan(c.memTotal.load());
            // (cut as the read in the block cuts them where all have room: the limit for LZW alone)
            uint64_t need = 0;
            cutToRoom(~(uint64_t)0 >> 1, 0, minPart, [&](){ return need = planLent(); });
            const uint64_t least = need >= ((uint64_t)16 << 20) ? leastBlock() : 0;
            if(least){
                tell->needed = planNeed;
                tell->used = freeUsed + room.held;
                tell->least = least;
                tell->isShort = true;
                toldShort = {&c, reads[0].out, was, freeUsed, hostKeep, pinnedDecodes};
                // (its pinned buffers stay for the read after this one, which lets go of them as it ends: let go here, above
                // CPPTIFF_GPU_KEEP_MB's cap, a read that borrows would make others)
                hostRoute = false;
                throw GpuFail("the parts of this read as planned need more GPU memory than is free ("+std::to_string(room.want >> 20)+
                              " MiB beside what the library holds, "+std::to_string(freeUsed >> 20)+" MiB free; GpuTiffScratch::askShort)");
            }
            // (too little to borrow, or not worth it: on as a read with no scratch, whose parts these are)
            counted = byCount;
            plan(was);
            room = roomFor();
            const uint64_t pinnedParts = own.parts;
            planOwn(true);
            own.parts = pinnedParts;
            planNeed = 0;
        }
        // The part's reads: a unit each, but runs of uncompressed units that follow each other in the file and in
        // the staging read with one call each, of at most 4 MB (as the CPU reader reads a slice's strips: on
        // network storage every read call costs). A part that only reads hands each thread runs of about a quarter
        // of its share at a time, in the file's order: one at a time each thread's reads jumped around the file,
        // which made cold reads of small deflate strips from VAST 1.7-2.2 times as slow (the NFS client's
        // read-ahead follows each open file's reads); a part that decodes on the host (LZW with CPPTIFF_GPU_LZW=0,
        // and the codecs the GPU does not decode) hands them out one at a time, which balances the decoding (warm
        // LZW 1.13 times as fast as in runs; cold as fast), as runs of 16 did not (a part of a few dozen big strips
        // left most threads idle)
        typedef std::vector<std::pair<size_t, size_t>> Tasks;
        auto tasksOf = [](const std::vector<Planned> &us, const Part &p, const uint64_t most){
            Tasks tasks;
            for(size_t i = p.begin; i < p.end; i++){
                const Planned &q = us[i];
                if(!tasks.empty() && q.how == Raw){
                    const size_t f = tasks.back().first, l = tasks.back().second - 1;
                    const Planned &prev = us[l];
                    if(prev.how == Raw && prev.read == q.read && prev.at + prev.stored == q.at && prev.stage + prev.stored == q.stage &&
                       q.stage + q.stored - us[f].stage <= most){
                        tasks.back().second = i + 1;
                        continue;
                    }
                }
                tasks.push_back({i, i + 1});
            }
            return tasks;
        };
        // (tasks first to last of part p of us, their strips put where byte at of the part's staging is at to. readBad: the reads with a strip that cannot be read; stripWork: what
        // each zstd strip of the part takes, by its place in the part; holds, if not null: what all of them hold, for the forecast)
        // (place: the room in front of the part's decode buffer and where its end mark goes; look: where the zstd strips go whose headers ask for more room than that place has)
        struct Place { uint64_t front, end; };
        struct Look { size_t i; ZstdAllows allows; uint64_t front; };     // (front: what followSome was told is in front)
        auto fillTasks = [&](const std::vector<Planned> &us, const Part &p, const Tasks &tasks, const size_t first, const size_t last, uint8_t* const to, const uint64_t at, const bool decodes, const bool trees,
                         std::atomic<uint8_t>* const readBad, std::vector<uint64_t> &stripWork, cpptiff_forecast::Work* const holds, const Place &place, std::vector<Look> &look){
        const int64_t run = decodes ? 1 : std::max<int64_t>(1, (int64_t)(last - first)/(4*(int64_t)threads));
        const uint32_t countVersion = zstdCountVersion(a);
        const bool notKnown = testHook("nvcount", 1);
        const bool noTree = trees && testHook("trees", 0), tellGaps = testHook("gaps", 0);
        // (for tests, CPPTIFF_GPU_TEST_FAIL=slowread:<ms>: every eighth of the reads sleeps so long, as one that waits for its storage)
        // (nap:<us>: the call's first read sleeps so long, as one that waits for another thread's of the same page)
        const uint64_t slow = testHookNumber("slowread", 0), nap = p.begin ? 0 : testHookNumber("nap", 0);
        // (each thread's share ends before the loop's barrier: see StorageSeen)
        std::vector<cpptiff_forecast::Work> held(holds ? (size_t)threads : 0);
        #pragma omp parallel num_threads(threads)
        {
        const StorageSeen::Share share(lending.storage);
        #pragma omp for schedule(dynamic, run) nowait
        for(int64_t ti = (int64_t)first; ti < (int64_t)last; ti++){
            const Planned &q = us[tasks[(size_t)ti].first];
            const Planned &last = us[tasks[(size_t)ti].second - 1];
            if(rs[q.read].cpu || readBad[q.read]) continue;
            if(slow && ti % 8 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(slow));
            if(nap && !ti) std::this_thread::sleep_for(std::chrono::microseconds(nap));
            const int t = omp_get_thread_num();
            TIFF* tif = hs.get(t, q.read);
            bool ok = tif != nullptr;
            uint8_t* dst = to + (q.stage - at);
            if(ok && q.was != Raw && tailDecoded(tif, q, dst, hs.raw[(size_t)t])){}
            else if(ok && q.how == Host){
                ok = toDirectory(tif, q.dir, rs[q.read].info);
                const tmsize_t n = !ok ? -1 : q.tiled ? decodeTile(tif, q.strile, dst, (tmsize_t)q.decoded, hs.raw[(size_t)t])
                                                    : decodeStrip(tif, q.strile, dst, (tmsize_t)q.decoded, hs.raw[(size_t)t]);
                ok = ok && n == (tmsize_t)q.decoded;
            }
            else if(ok){
                const uint64_t n = last.stage + last.stored - q.stage;
                thandle_t h = TIFFClientdata(tif);
                ok = TIFFGetSeekProc(tif)(h, (toff_t)q.at, SEEK_SET) == (toff_t)q.at &&
                     (uint64_t)TIFFGetReadProc(tif)(h, dst, (tmsize_t)n) == n;
                // (a zlib stream nvCOMP takes: deflate, no preset dictionary, a valid header check)
                if(ok && q.how == GpuDeflate)
                    ok = (dst[0] & 0x0F) == 8 && (dst[0] >> 4) <= 7 && !(dst[1] & 0x20) && ((dst[0] << 8) | dst[1]) % 31 == 0;
                // (a zstd frame laid out as zstd decodes it, as far as its headers tell, and of the strip's size:
                // nvCOMP does not check its input, so frames are checked first)
                if(ok && q.how == GpuZstd) {
                    cpptiff_forecast::Work w;
                    ZstdAllows may;
                    ok = zstdFrameOk(dst, q.stored, q.least, q.decoded, w, trees, may) && !noTree;
                    const uint64_t inFrontOf = place.front + q.decOff, size = place.front + place.end;
                    const bool stays = may.reach.staysIn(inFrontOf, size);
                    if(ok && !stays){
                        #pragma omp critical(cpptiffLook)
                        look.push_back({tasks[(size_t)ti].first, may, 0});
                    }
                    // (for tests, CPPTIFF_GPU_TEST_FAIL=gaps:0: said for each strip, and nothing fails)
                    if(tellGaps) std::fprintf(stderr, "cpptiff test hook gaps: %llu behind, %llu in front, %llu decoded, up to %llu on, %llu back, %s%s\n", (unsigned long long)(size - inFrontOf),
                                              (unsigned long long)inFrontOf, (unsigned long long)q.decoded, (unsigned long long)may.reach.most, (unsigned long long)may.reach.front, stays ? "stays" : "looked at", may.reach.staysIn(may.reach.front, may.reach.front + may.reach.most) ? "" : ", not known");
                    const uint64_t need = ok && !notKnown ? cpptiff_forecast::workBytes(w, countVersion, 0) : 0;
                    // (0: a need that is not known)
                    ok = need != 0;
                    stripWork[tasks[(size_t)ti].first - p.begin] = need;
                    if(holds) addWork(held[(size_t)t], w);
                }
            }
            if(!ok) readBad[q.read] = 1;
        }
        }
        for(const cpptiff_forecast::Work &w : held) addWork(*holds, w);
        };
        // (the sequences of the strips in look followed, once all are read, by the same threads: the reading goes in long runs of neighbours, and most of
        // these strips are neighbours, at the part's end. The biggest first, one at a time, small ones in short runs. One that does not come out
        // at its size sends its read to the CPU, as a damaged header does)
        auto followLooks = [&](const std::vector<Planned> &us, std::vector<Look> &look, uint8_t* const to, const uint64_t at, std::atomic<uint8_t>* const readBad){
            if(look.empty()) return;
            std::sort(look.begin(), look.end(), [&](const Look &x, const Look &y){ return us[x.i].stored != us[y.i].stored ? us[x.i].stored > us[y.i].stored : x.i < y.i; });
            const int64_t few = std::max<int64_t>(1, std::min<int64_t>((int64_t)look.size()/(8*(int64_t)threads), (int64_t)(((uint64_t)256 << 10)/std::max<uint64_t>(us[look[0].i].decoded, 1))));
            std::atomic<int64_t> nextLook{0};
            const bool tellGaps = testHook("gaps", 0), noFollow = testHook("follow", 0);     // (for tests: follow:0, a strip followed is refused)
            #pragma omp parallel num_threads(threads)
            {
            // (each thread takes `few` of them in turn, and has two on their way at once while there are enough for all)
            // (the tables: see zstdFollowed. A thread without memory for them takes none; those that none took go to the CPU, below)
            const std::unique_ptr<cpptiff_zstdcheck::FollowTables> tables(new(std::nothrow) cpptiff_zstdcheck::FollowTables());
            const int64_t all = (int64_t)look.size();
            int64_t mine = 0, end = 0;
            const auto looked = [&](const Look &l, const bool ok){
                if(!ok || noFollow) readBad[us[l.i].read] = 1;
                if(tellGaps) std::fprintf(stderr, "cpptiff test hook gaps: followed, %llu in front, held to %llu\n", (unsigned long long)us[l.i].decOff, (unsigned long long)l.front);
            };
            if(tables) cpptiff_zstdcheck::followSome([&](cpptiff_zstdcheck::FrameAt &a, const bool second) -> int64_t {
                while(true){
                    if(mine == end){
                        if(second && nextLook.load(std::memory_order_relaxed) + few*threads > all) return -1;
                        mine = nextLook.fetch_add(few, std::memory_order_relaxed);
                        end = std::min(mine + few, all);
                        if(mine >= all){ mine = end = 0; return -1; }
                    }
                    Look &l = look[(size_t)mine++];
                    const Planned &q = us[l.i];
                    if(readBad[q.read]) continue;
                    a = {to + (q.stage - at), q.stored, l.allows.least, 0};
                    l.front = a.inFront;
                    return mine - 1;
                }
            }, [&](const int64_t i, const bool ok, const cpptiff_zstdcheck::Followed &made){
                Look &l = look[(size_t)i];
                const Planned &q = us[l.i];
                if(!ok && l.allows.least < l.allows.most) return looked(l, zstdFollowed(to + (q.stage - at), q.stored, l.allows));
                if(ok){ l.allows.reach.front = 0; l.allows.reach.most = made.at; }
                looked(l, ok);
            }, *tables);
            }
            for(size_t i = (size_t)std::max<int64_t>(nextLook.load(), 0); i < look.size(); i++) readBad[us[look[i].i].read] = 1;
        };
        // The bytes of a part, units first to last, read before its block is asked for: where the lender holds up the program's other threads while the block is
        // out, nothing may be read from storage then. Into the pinned buffer that all parts go through, at the places that they have in a part of a block
        // with just these units: layOut counts them from 0. On a copy of the units, as the read's own plan has written its places into them. What each strip
        // takes of nvCOMP's memory is counted by the loop that reads it, and kept with the bytes. false, and nothing marked, where a strip cannot be read or
        // is not sound (the read's own way finds it), where the CPU has a strip to decode, or where the buffer does not hold the part whole
        // (tooBig: nothing was read, as the buffer is too small)
        struct ReadAhead { bool there = false, tooBig = false; Part part; std::vector<Planned> units; std::vector<uint64_t> work; cpptiff_forecast::Work holds; } ahead;
        auto readAhead = [&](const size_t first, const size_t last){
            ahead = ReadAhead();
            for(size_t i = first; i < last; i++) if(units[i].how == Host && units[i].was == Raw) return false;
            ahead.units = units;
            Part &p = ahead.part;
            p.begin = first;
            p.end = last;
            layOut(ahead.units, p, c, packed);
            if(!window || p.staging > window->hostBytes){ ahead.tooBig = true; return false; }
            const auto tf = std::chrono::steady_clock::now();
            std::unique_ptr<std::atomic<uint8_t>[]> bad(new std::atomic<uint8_t>[rs.size()]);
            for(size_t i = 0; i < rs.size(); i++) bad[i] = 0;
            ahead.work.resize(p.nGpu[Zstd] ? last - first : 0);
            const Tasks tasks = tasksOf(ahead.units, p, (uint64_t)4 << 20);
            std::vector<Look> look;
            // (in the block the part's own layout: no room around it)
            fillTasks(ahead.units, p, tasks, 0, tasks.size(), window->host, 0, false, true, bad.get(), ahead.work, &ahead.holds, {0, p.endMark}, look);
            followLooks(ahead.units, look, window->host, 0, bad.get());
            tFill += secondsSince(tf);
            for(size_t i = 0; i < rs.size(); i++) if(bad[i]) return false;
            return ahead.there = true;
        };
        // (whether part p of the plan there is now has the strips just where they were read to)
        auto asRead = [&](const Part &p){
            const Part &q = ahead.part;
            if(p.begin != q.begin || p.end != q.end || p.staging != q.staging || p.unitsAt != q.unitsAt || p.endMark < q.endMark) return false;
            for(size_t i = p.begin; i < p.end; i++) if(units[i].stage != ahead.units[i].stage || units[i].how != ahead.units[i].how || units[i].decOff != ahead.units[i].decOff) return false;
            return true;
        };
        // The ways through a block that a read may offer its lender, fewest parts first. Reckoned from sums over the units first to last, which are
        // only read: layOut writes the places of a plan into them, and the read goes on by its own plan where nothing is lent. An offer has room
        // for the plan that a block of its size is given: the strips rounded up as layOut places them, the tables of the biggest part, and nvCOMP's
        // memory for as many strips and bytes as the biggest part has. Its parts end where the sums of the decoded bytes come to their share
        // (blockCounted: a block's parts are planned by the count, as the read's own are, or could be: a read whose own way is by the CPU is not, see counted,
        // but it needs no more room in a block than another)
        const bool ownCounted = counted;
        bool blockCounted = counted;
        struct LentWay { uint64_t parts = 0, bytes = 0; std::vector<size_t> ends; };
        auto waysFor = [&](const size_t first, const size_t last, const uint64_t most = 256) -> std::vector<LentWay> {
            std::vector<LentWay> ways;
            if(last <= first) return ways;
            struct Sum { uint64_t staged = 0, room = 0, given = 0, cut = 0; uint32_t n[NKinds] = {0, 0, 0}, lists = 0, tails = 0; };
            std::vector<Sum> sums(last - first + 1);
            uint64_t biggest[NKinds] = {0, 0, 0}, in[NCodecs], out[NCodecs];
            for(int k = 0; k < NCodecs; k++){ in[k] = std::max<uint64_t>(c.align[k].input, 8); out[k] = std::max<uint64_t>(c.align[k].output, 16); }
            for(size_t i = first; i < last; i++){
                const Planned &q = units[i];
                Sum &x = sums[i - first + 1];
                x = sums[i - first];
                const int kind = q.how == GpuZstd ? Zstd : q.how == GpuDeflate ? Deflate : q.how == GpuLzw ? LzwKind : -1;
                x.staged += kind < 0 ? alignUp(q.decoded, 16) : alignUp(q.stored, kind == LzwKind ? 8 : in[kind]);
                if(kind >= 0){
                    x.room += kind == LzwKind ? alignUp(roomOf(q), 16) : alignUp(roomOf(q) + markBytes, out[kind]);
                    x.n[kind]++;
                    x.given += roomOf(q);
                    x.cut += kind == Zstd && q.least < q.decoded ? roomOf(q) : 0;
                    biggest[kind] = std::max(biggest[kind], roomOf(q));
                }
                x.lists += q.u.predictor == PREDICTOR_HORIZONTAL;
                x.tails += q.was == GpuZstd;
            }
            const Sum &all = sums.back();
            const uint64_t whole = std::max(all.staged, all.room), limit = std::min(all.n[LzwKind] && !all.n[Zstd] && !all.n[Deflate] ? lzwPartMax : ~(uint64_t)0,
                                                                                   limitSet ? partMax : readPartLimit(codecBytes, codecUnits, c.sms, c.memTotal.load()));
            size_t one = 0;
            // (what a part of m strips of a codec and total bytes is given for nvCOMP; 0: it cannot say)
            auto named = [&](const int k, const uint64_t m, const uint64_t total) -> size_t {
                NvcompOpts o{};
                size_t t = 0;
                if(a->tempSize6[k]) queuedBeside(slots[0]->stream);
                const int r = a->tempSize6[k] ? a->tempSize6[k](m, biggest[k], o, &t, total, slots[0]->stream) : a->tempSize5[k] ? a->tempSize5[k](m, biggest[k], o, &t, total) : -1;
                return r ? 0 : std::max<size_t>(t, 16);
            };
            for(const uint64_t n : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256}){
                if(n > most || n > last - first || (n > 1 && whole/n < ((uint64_t)8 << 20))) break;
                LentWay w;
                w.parts = n;
                size_t from = first;
                for(uint64_t j = 1; j <= n; j++){
                    size_t end = last;
                    if(j < n){
                        // (by the strips' room, or their stored bytes where the GPU decodes none)
                        const auto part = [&](const Sum &x){ return all.room ? x.room : x.staged; };
                        const uint64_t to = (uint64_t)((double)part(all)*(double)j/(double)n);
                        end = first + (size_t)(std::lower_bound(sums.begin(), sums.end(), to, [&](const Sum &x, const uint64_t v){ return part(x) < v; }) - sums.begin());
                        end = std::min(std::max(end, from + 1), last - (size_t)(n - j));
                    }
                    w.ends.push_back(end);
                    from = end;
                }
                // (the part with the most of each codec's bytes and strips is what nvCOMP is asked about, once)
                uint64_t holds = 0, streams[NCodecs] = {0, 0}, total[NCodecs] = {0, 0};
                from = first;
                for(const size_t end : w.ends){
                    const Sum &x = sums[from - first], &y = sums[end - first];
                    holds = std::max({holds, y.staged - x.staged, y.room - x.room});
                    uint64_t of[NCodecs] = {0, 0};
                    if(all.n[Zstd] && all.n[Deflate]) for(size_t i = from; i < end; i++) if(units[i].how == GpuZstd || units[i].how == GpuDeflate) of[units[i].how == GpuZstd ? Zstd : Deflate] += roomOf(units[i]);
                    if(!all.n[Zstd] || !all.n[Deflate]) of[all.n[Zstd] ? Zstd : Deflate] = y.given - x.given;
                    for(int k = 0; k < NCodecs; k++){
                        const uint64_t fill = k == Zstd ? fillFrames(y.tails > x.tails, y.n[k] - x.n[k]) : 0;
                        streams[k] = std::max<uint64_t>(streams[k], y.n[k] - x.n[k] + fill);
                        total[k] = std::max(total[k], of[k] + fill*fillBytes);
                    }
                    from = end;
                }
                if(holds > limit && w.ends.size() < last - first) continue;
                size_t temp = 0;
                uint64_t behind = 0;
                bool sized = true;
                for(int k = 0; k < NCodecs && sized; k++) if(streams[k]){
                    size_t t = named(k, streams[k], total[k]);
                    if(k == Zstd && blockCounted){
                        if(!one) one = named(Zstd, 1, biggest[Zstd]);
                        sized = one != 0;
                        // (each part by what its own strips are thought to take, see Part::cutRoom: the most that any is given, and the most end room)
                        uint64_t given = 0;
                        from = first;
                        if(t && one) for(const size_t end : w.ends){
                            const Sum &x = sums[from - first], &y = sums[end - first];
                            uint64_t its = 0;
                            given = std::max(given, countedTemp(t, needPerByte.of(y.given - x.given, y.cut - x.cut), one, its));
                            behind = std::max(behind, its);
                            from = end;
                        }
                        if(given) t = (size_t)given;
                    }
                    sized = sized && t;
                    temp = std::max(temp, t);
                }
                if(!sized) break;
                std::vector<LentPart> needs;
                from = first;
                for(const size_t end : w.ends){
                    const Sum &x = sums[from - first], &y = sums[end - first];
                    uint64_t gpu = 0;
                    for(int k = 0; k < NKinds; k++) gpu += y.n[k] - x.n[k];
                    const bool nv = y.n[Zstd] - x.n[Zstd] + y.n[Deflate] - x.n[Deflate] > 0;
                    // (the small frames beside them, see fillFrame)
                    const uint64_t fill = fillFrames(y.tails > x.tails, y.n[Zstd] - x.n[Zstd]);
                    // (between the codecs' strips layOut rounds up once more each)
                    const uint64_t staging = alignUp(y.staged - x.staged + 16 + in[Zstd] + in[Deflate], 64) + (end - from)*sizeof(Unit) + alignUp((uint64_t)(y.lists - x.lists)*4, 64) + 40*(gpu + fill) + (fill ? 64 : 0);
                    const uint64_t decoded = y.room - x.room + (y.n[Zstd] > x.n[Zstd] ? frontGap(biggest[Zstd]) : 0) + (all.n[Zstd] && all.n[Deflate] ? out[Deflate] : 0) + (nv ? 16 + endGap + behind + markBytes : 0);
                    const size_t need[4] = {(size_t)staging, (size_t)std::max<uint64_t>(decoded, 16), (size_t)workNeed(gpu + fill, fill), nv ? temp : 0};
                    needs.push_back(lentPart(need));
                    from = end;
                }
                w.bytes = alignUp(lentBlock(needs.data(), needs.size(), n == 2), (uint64_t)2 << 20);
                // (three parts, two in flight, take more than two in turn: only what a smaller piece serves is another offer)
                if(ways.empty() || w.bytes < ways.back().bytes) ways.push_back(std::move(w));
            }
            return ways;
        };
        // Whether this read asks its lender for memory, and what became of it: once, here, where the slots are set up and the pinned buffers of its
        // own way made, nothing of it queued and nothing changed that its own way goes by. It asks only where a forecast says that a block makes it
        // faster by more than the question costs; returns the number of the way whose block it has, from 1 on, 0 for none
        std::vector<LentWay> ways;
        GpuTiffScratch::Piece pieces[8];
        // (what a question is made of, kept for those after the first: the forecast's, and the program's side of it)
        struct Asking { GpuTiffScratch::Need need; GpuTiffScratch::Offer offer; cpptiff_forecast::Question q; bool zstd = false, always = false; uint64_t says = 2; double before = 0; } asking;
        // (n parts alike of so much)
        auto batchesOf = [](const double stored, const double decoded, const double frames, const double strips, const uint64_t n){
            cpptiff_forecast::Batch b;
            b.stored = stored/(double)n; b.decoded = decoded/(double)n; b.frames = frames/(double)n; b.units = strips/(double)n;
            b.times = (int)n;
            return b;
        };
        // (when the read's own work began, without the buffers made and the files opened, which cost the same in each way)
        auto spentBefore = [&]() -> double { return 1e3*secondsSince(caller.start) - lending.makingMs - 1e-6*(double)lending.storage.openNs.load()/threads; };
        auto putQuestion = [&]() -> uint64_t {
            Lending &l = lending;
            l.questions++;
            l.given = l.gaveBack = false;
            l.lookAtLocks("asked", {&shortLook.m});
            const auto t = std::chrono::steady_clock::now();
            const uint64_t got = l.thread->lend(asking.need, pieces);
            const double answered = 1e3*secondsSince(t);
            l.who->askMs += answered;
            c.lend.answerUs.store((uint32_t)std::min(1e9, 1e3*answered));
            if(!got) l.who->state = GpuTiffScratch::Nothing;
            return got;
        };
        // (on: a read that asks for each part by itself, from the part at hand on, see cutForParts; lent: how many ran in a block)
        struct PartByPart { bool on; size_t &lent; } partly{false, partsLent};
        // The question for the strips first to last, part `part` of the read from 0 on, put once their bytes are read: whatever is left of the read (own,
        // by its own way; best, in blocks) is priced again, by the headers of all these strips, and the one offer of bytes names this part's share
        // of the time, from 0 to 1. After a no the bytes are forgotten, and the read's own way reads them again: all that it took is booked, see
        // Lending::askedAll
        auto askRead = [&](const size_t first, const size_t last, const size_t part, const cpptiff_forecast::Batch &own, const cpptiff_forecast::Batch &best, const uint64_t bytes, const double share) -> uint64_t {
            typedef GpuTiffScratch S;
            namespace f = cpptiff_forecast;
            Lending &l = lending;
            const auto inVain = [&](const char* const why, const Lending::Vain what = Lending::Unread) -> uint64_t {
                const bool tooBig = ahead.tooBig;
                ahead = ReadAhead();
                ahead.tooBig = tooBig;
                l.answered = what;
                l.step = why;
                return 0;
            };
            const auto began = std::chrono::steady_clock::now();
            if(!readAhead(first, last)) return inVain("its strips cannot be read first");
            l.readMs = 1e3*secondsSince(began);
            // (the forecast once more, from the headers of all strips)
            f::Question q = asking.q;
            q.own.batches = &own;
            q.lent.batches = &best; q.lent.count = 1; q.lent.inFlight = 1;
            q.before = asking.before;
            if(asking.zstd) q.work = &ahead.holds;
            f::Answer x = f::ask(c.lend.zstd, l.constants, q);
            // (from the second part on only the two times decide: what else ask goes by, whether enough was learnt and what a loan may cost, is of a read that begins)
            if(part && x.counts && x.lentMs > 0 && x.lentMs < x.zeroMs) x.way = f::Borrow;
            if(asking.says < 2) x.way = asking.says ? f::Borrow : f::AsWithZero;
            l.rest = x;
            // (what is taught is the whole read's time, with the answer that was of the whole read)
            if(!part){ l.answer = x; l.all.assign(1, x); }
            // (for tests, CPPTIFF_GPU_TEST_FAIL=partsays:0: what the forecast is told of each part)
            if(testHook("partsays", 0)) std::fprintf(stderr, "cpp-tiff lending part %zu: strips %zu to %zu, stored %.0f, decoded %.0f, frames %.0f, strips left %.0f, parts %d, as with 0 %.3f ms\n", part, first, last,
                                                     own.stored*own.times, own.decoded*own.times, own.frames*own.times, own.units*own.times, own.times, x.zeroMs);
            if(x.way != f::Borrow && !asking.always) return inVain("as with 0, by all its strips");
            // (the program's work on the caller's stream, waited for before the lender holds up anybody: where it is known how long that work goes on, for
            // that long and for what the block is told to win, from the call's beginning)
            const double most = asking.always || x.busyMs < 0 ? 1e300 : x.busyMs + std::max(0.0, x.zeroMs - x.lentMs);
            const auto since = std::chrono::steady_clock::now();
            CUresult there;
            for(;;){
                if(!streamFree(a, s)) return inVain("a capture");
                there = a->cuEventQuery(l.events.first);
                if(there != 600 /* CUDA_ERROR_NOT_READY */) break;
                if(1e3*secondsSince(caller.start) > most || secondsSince(since) > timeout) return inVain("the program's work goes on");
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            l.stoodMs += 1e3*secondsSince(since);
            l.stoodTo = l.at(std::chrono::steady_clock::now());
            if(there) return inVain("the stream cannot be asked");
            // (a value of its own, not what asking cost the read, see Lending::cost: for how long the block is out from here on, and what the read takes from here on
            // without it, its bytes read again. The program's work is done)
            q.busyMs = 0;
            const f::Answer now = f::ask(c.lend.zstd, l.constants, q);
            asking.offer = {bytes, 1, std::max(0.0, share*(now.offerMs - asking.before - 1e-3*c.lend.answerUs.load()) - l.readMs)};
            S::Need &need = asking.need;
            need.offers = &asking.offer; need.count = 1; need.part = part; need.restReads = 0; need.zeroMs = l.always ? 0 : partly.on ? share*std::max(0.0, now.zeroMs - asking.before) : now.zeroMs;
            const uint64_t got = putQuestion();
            if(got){ l.step = "lent"; l.got = true; return got; }
            return inVain("nothing lent", l.refusedBy());
        };
        // A read whose bytes the pinned buffer does not hold at once, or the piece that its lender has, and which goes by the CPU else: cut to parts that
        // both hold, one at a time, and the lender asked for each when its bytes are read. The parts are those that a block is offered for where the lender lends at
        // once (waysFor), the fewest of at most 64 MiB of the image each
        const uint64_t partlyMost = testHookNumber("partmost", 64) << 20;
        auto cutForParts = [&](const uint64_t piece){
            // (what a caller that passed a scratch is told that the read needs is the uncut parts')
            if(scratch || kept) planLent();
            const std::vector<Part> was = parts;
            const uint64_t need = planNeed;
            trying = onlySized = false;
            counted = blockCounted;
            bool fits = false;
            for(const LentWay &way : waysFor(0, units.size())){
                if(way.parts < 2) continue;
                fits = true;
                size_t from = 0;
                for(size_t j = 0; j < way.ends.size() && fits; from = way.ends[j++]){
                    uint64_t image = 0;
                    for(size_t i = from; i < way.ends[j]; i++) image += units[i].least;
                    fits = image <= partlyMost;
                    if(!fits) break;
                    const std::vector<LentWay> w = waysFor(from, way.ends[j], 1);
                    fits = !w.empty() && w[0].bytes <= piece;
                }
                if(!fits) continue;
                parts.clear();
                from = 0;
                for(const size_t end : way.ends){
                    Part p;
                    p.begin = from;
                    p.end = from = end;
                    layOut(units, p, c, packed);
                    fits = fits && p.staging <= stagingLimit;
                    parts.push_back(p);
                }
                if(fits) break;
            }
            // (else uncut: toPinned gives every strip its place anew)
            if(!fits){ parts = was; planNeed = need; counted = ownCounted; }
            nParts = parts.size();
            return partly.on = fits;
        };
        auto askForPart = [&](const size_t pi) -> uint64_t {
            const Part p = parts[pi];
            lending.asksAgain();
            if(pi) asking.before = spentBefore();
            double stored = 0, decoded = 0, frames = 0, mine = 0;
            for(size_t i = p.begin; i < units.size(); i++){
                const Planned &q = units[i];
                stored += (double)q.stored;
                decoded += (double)q.least;
                frames += q.how == GpuZstd || q.how == GpuDeflate;
                if(i < p.end) mine += (double)q.least;
            }
            const uint64_t left = parts.size() - pi;
            const cpptiff_forecast::Batch rest = batchesOf(stored, decoded, frames, (double)(units.size() - p.begin), left);
            asking.q.own.inFlight = left > 1 ? 2 : 1;
            ways = waysFor(p.begin, p.end, 1);
            uint64_t got = 0;
            if(!ways.empty()) got = askRead(p.begin, p.end, pi, rest, rest, ways[0].bytes, decoded > 0 ? mine/decoded : 1);
            return got;
        };
        auto askToLend = [&]() -> uint64_t {
            typedef GpuTiffScratch S;
            Lending &l = lending;
            S::Lender &who = *l.who;
            const auto no = [&](const char* const why) -> uint64_t { l.step = why; return 0; };
            // (also one in a pause, which asks nobody)
            StorageSeen::shortOne();
            // (the image's own bytes, which the forecast's prices are of: not the room of a slice's short last strip)
            const double decodedAll = (double)std::accumulate(units.begin(), units.end(), (uint64_t)0, [](const uint64_t n, const Planned &q){ return n + q.least; });
            // (start: what such a read counts for nvCOMP's start with CPPTIFF_GPU_LEND=0, whether it has started since or not. One that would start it there goes that way. Any other goes by
            // the CPU: where it has started, it may borrow all the same, its own way planned and its pinned buffer made only where it asks; where not, the forecast alone is asked, and
            // nvCOMP may be started once the read has ended, see lateStart)
            const bool toCpu = start && isShort && !strict && !shortNow && !testHook("shortread", 2) && (allThisWay || testHook("shortread", 1) || (!ownWorth && byCpu)), later = l.atOnce || start;
            if(!later && (!window || pinnedRefused)) return no("no pinned buffer");
            if(c.hadLost.load() || c.cannotTell.load()) return no("work was set aside");
            if(turn.held || turn.wanting) return no("it waited for its turn");
            if(othersUnderWay(c)) return no("another call is under way");
            const bool toStart = unused[Zstd] && !unused[Deflate] && !l.always && toCpu && who.when == S::ByForecast && !c.eager && !c.startRefused.load() && !testHook("latestart", 0);
            if(((unused[Zstd] || unused[Deflate]) && !toStart) || (start && !toCpu)) return no("nvCOMP has not started");
            if(!l.events.recorded) return no("no event");
            // (zstd, with little else beside it. Strips stored as they are or decoded by the CPU gain nothing in a block; deflate and two codecs do not)
            const uint64_t asRead = (uint64_t)decodedAll - imageBytes - onHost;
            const bool zstd = strips[Zstd] && !strips[Deflate] && !strips[LzwKind] && (double)asRead <= decodedAll/16;
            // (too little time spent in such reads for a start: it goes on as one that cannot come to a start, and only its time counts)
            if(toStart && zstd && c.lend.late.tooEarly(decodedAll)){ l.earlyBytes = decodedAll; return no("nvCOMP has not started"); }
            // (a read of CPPTIFF_GPU_LEND=1, whose parts are not cut before one is refused: as they will be then, see again. Laid out anew after a no)
            if(later) planOwn(false);
            if(start) own.parts = cpuParts();
            const bool always = l.always, fails = strict && (!own.fits || c.lend.failed(who.kind, decodedAll).load());
            if(!zstd && !always) return no("not a kind that borrows");
            if(who.when == S::ElseFails && !fails) return no("it works without");
            l.decoded = decodedAll;
            l.saidFits = strict && own.fits;
            // (for tests, CPPTIFF_GPU_TEST_FAIL=paused:0: a pause that never ends)
            if(!l.noPause && !fails && (!c.lend.mayAsk(who.kind, decodedAll, l.asksForAll) || testHook("paused", 0))){
                // (for a lender that must know of each read that is short, asked or not: by the CPU time of the program's other threads from one to the next)
                who.reason = c.lend.forOthers(who.kind, decodedAll) ? S::OthersRun : S::NoRoom;
                return no("a pause");
            }
            // (all from here on is done only by a read that asks, see Lending::askedAll)
            const auto from = std::chrono::steady_clock::now();
            l.from = from;
            l.asking = true;
            // The way it goes if nothing is lent, as chosen below: by the CPU, or in parts of what has room, two at a time where they are big enough
            namespace f = cpptiff_forecast;
            const int cpus = std::min(threads, omp_get_num_procs());
            const bool byHost = own.cpu, two = !tight && parts.size() > 1;
            uint64_t storedAll = 0;
            for(const Planned &q : units) storedAll += q.stored;
            const auto batches = [&](const uint64_t n){ return batchesOf((double)storedAll, decodedAll, (double)codecUnits, (double)units.size(), n); };
            // (the parts planned for it, see planOwn)
            l.ownTold = byHost ? own.parts : parts.size();
            l.toldCpu = byHost;
            const f::Batch ownBatch = batches(l.ownTold);
            f::Question q;
            q.own.batches = &ownBatch; q.own.count = 1; q.own.inFlight = two ? 2 : 1;
            q.cpus = cpus; q.zeroOnCpu = byHost; q.zeroFails = fails; q.work = &seen;
            if(!c.lend.clock.load()){
                int kHz = 0, sms = 0;
                if(a->cuDeviceGetAttribute(&kHz, 13 /* CU_DEVICE_ATTRIBUTE_CLOCK_RATE */, (CUdevice)c.dev)) kHz = 0;
                if(a->cuDeviceGetAttribute(&sms, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, (CUdevice)c.dev)) sms = 0;
                // (a driver that names no clock: one that no card has, for which there are no prices)
                const double ghz = f::pricedClock(c.cc/10, 1e-6*kHz, sms);
                c.lend.clock.store(ghz > 0 ? ghz : 0.001);
            }
            l.constants = f::constantsFor(c.cc/10, c.lend.clock.load(), false);
            // (what a read in a lent block takes beyond its plan: 0 in place of the prices' own 0 to 2.9 ms. On the four cards with prices at least a quarter of the reads measured
            // took no more than that, and with 0 more loops of short reads find a block that makes them faster, while none came out more than 2 % slower than without borrowing)
            l.constants.lentMs = 0;
            const f::Batch wholeBatch = batches(1);
            f::Plan atBest;
            atBest.batches = &wholeBatch; atBest.count = 1;
            if(!always && !fails && f::mostGainMs(l.constants, (double)storedAll, decodedAll, (double)codecUnits, cpus, byHost, q.own, atBest) < c.lend.questionMs()) return no("little to win");
            const double before = spentBefore();
            struct Timing {
                Lending &l; Ctx &c; const std::chrono::steady_clock::time_point from;
                // (a read turned away for "little to win" renews nothing: so one question that another program held up counts as twice the one before it at most, and none counts for longer than questionHolds says)
                ~Timing(){
                    l.questionMs = l.tookMs = 1e3*secondsSince(from);
                    if(l.asked && !l.toStart) c.lend.questionTook(l.costMs = l.cost());
                }
            } timing{l, c, from};
            l.toStart = toStart;
            l.askedAt = l.at(from);
            // (the strips' headers, where the plan by the count has not looked at them)
            if(zstd){
                if(!looked) blockCounted = lookAtStrips(true) && isShort && !start && !limitSet;
                l.looks += seen.frames > 0;
                if(!always && !fails && (!seen.frames || tailsCold())) return no("not in memory, or not understood");
            }
            // (is the caller's stream empty? Whatever was there held nothing of the read back: its GPU work comes after this)
            CUresult there = a->cuEventQuery(l.events.first);
            const bool waits = !toStart && there == 600 /* CUDA_ERROR_NOT_READY */ && c.lend.look.waits();
            while(waits && there == 600 && 1e3*secondsSince(l.events.at) < StreamLook::byMs) there = a->cuEventQuery(l.events.first);
            if(waits && !there) c.lend.look.late();
            if(there && there != 600) return no("the stream cannot be asked");
            l.empty = !there;
            q.busyMs = l.empty ? 0 : -1;
            // (busy: for how long the reads after this one can say, their event having a partner. Where the stream for that is refused, it counts as
            // a question in vain)
            if(!l.empty && !c.lend.askStream.load()){
                bool making = false;
                if(c.lend.making.compare_exchange_strong(making, true)){
                    CUstream made = nullptr;
                    if(!c.lend.askStream.load()){
                        l.tookMs = 1e3*secondsSince(from);
                        if(a->cuStreamCreate(&made, 1 /* CU_STREAM_NON_BLOCKING */)) c.lend.inVain(who.kind, decodedAll, l.cost(), l.cost(), std::chrono::duration_cast<std::chrono::nanoseconds>(from.time_since_epoch()).count());
                        else c.lend.askStream.store(made);
                    }
                    c.lend.making.store(false);
                }
                // (made by a read that can only come to a start: what that took is a cost of it)
                if(toStart) c.lend.late.tried(1e3*secondsSince(from));
                if(!always && !fails) return no("the program's work not timed yet");
            }
            // (for tests, CPPTIFF_GPU_TEST_FAIL=fixzero:<ms>, fixlent:<ms>: what the forecast learns of each way, in place of the times that reads take;
            // sayslend:1 and sayslend:0: what it says of every offer)
            const uint64_t says = testHookNumber("sayslend", 2);
            const uint64_t fixed0 = testHookNumber("fixzero", 0), fixed1 = testHookNumber("fixlent", 0);
            if(fixed0) c.lend.zstd.fixTimes((double)fixed0, (double)fixed1);
            q.before = before;
            l.beforeMs = before;
            ways = waysFor(0, units.size());
            std::vector<S::Offer> offers;
            std::vector<LentWay> kept;
            std::vector<f::Answer> answers;
            for(LentWay &w : ways){
                const f::Batch b = batches(w.parts);
                q.lent.batches = &b; q.lent.count = 1; q.lent.inFlight = w.parts > 2 ? 2 : 1;
                f::Answer x = f::ask(c.lend.zstd, l.constants, q);
                if(says < 2) x.way = says ? f::Borrow : f::AsWithZero;
                l.all.push_back(x);
                if(l.sizes < 16) l.told[l.sizes++] = Lending::Told{w.parts, x.lentMs};
                // (none taken: the one told to take the least)
                if(answers.empty() && (l.sizes == 1 || x.way == f::Borrow || x.lentMs < l.answer.lentMs)) l.answer = x;
                if(x.way != f::Borrow && (!always || (l.atOnce && x.counts && x.lentMs > x.zeroMs))) continue;
                // (for tests: a block of one part is not worth it here, one of more parts is)
                if(w.parts == 1 && testHook("onepart", 0)) continue;
                // (how long the pieces are out: not the asking, which is in the forecast's time (Constants::lentMs) and which a lender that weighs the offer takes off
                // itself. One that forgets what its answer took, as Python's does after 5 s, leaves it out once)
                offers.push_back({w.bytes, 1, std::max(0.0, x.offerMs - before - 1e-3*c.lend.answerUs.load())});
                answers.push_back(x);
                kept.push_back(std::move(w));
            }
            // (a size that is due to be compared with 0 and is told to be the fastest: the read is the comparison, for every size that is due, and asks nobody)
            const f::Answer* due = nullptr;
            double least = 1e300;
            for(const f::Answer &x : l.all){
                if(x.way == f::Borrow) least = std::min(least, x.lentMs);
                else if(x.due && (!due || x.lentMs < due->lentMs)) due = &x;
            }
            // (never one with CPPTIFF_GPU_STRICT that would fail as with 0: none of its answers is due, see Question::zeroFails)
            if(due && !always && due->lentMs < least){ l.answer = *due; answers.clear(); offers.clear(); }
            l.asked = zstd && !fails && !l.atOnce && l.answer.counts;
            if(l.asked) StorageSeen::met();
            l.offers = (int)offers.size();
            if(!answers.empty()) l.answer = answers[0];
            if(offers.empty()) return no("as with 0");
            if(toStart){
                l.wanted.swap(offers);
                l.wantedParts = kept[0].parts;
                return no("nvCOMP has not started");
            }
            // (nvCOMP started only so that reads can borrow: a loan only as far as the account of that goes)
            l.trial = !always && startedToLend(c);
            if(l.trial && !c.lend.late.mayLend(c.lend.late.risk(l.answer, l.constants))){
                c.lend.waited.fetch_add(1);
                return no("the trial waits");
            }
            ways.swap(kept);
            // (the second event, for the read that is given a block, made before anybody is asked)
            if(!l.events.second) l.events.second = l.events.make(false);
            if(!l.events.second) return no("no second event");
            // (a read of CPPTIFF_GPU_LEND=1 makes the pinned buffer of one that is short only here, and before it asks, as nothing is made while the block is out)
            if(later){
                pinAsShort();
                if(!window || pinnedRefused) return no("no pinned buffer");
            }
            // (a capture of the caller's stream begun since the entry: no question)
            if(!streamFree(a, s)) return no("a capture");
            S::Need &need = asking.need;
            std::memset(&need, 0, sizeof need);
            need.size = sizeof need; need.stream = s; need.context = ctx; need.callerContext = caller.facts.context;
            need.offers = offers.data(); need.count = offers.size(); need.restReads = ways[0].parts; need.zeroMs = l.always ? 0 : l.answer.zeroMs;
            asking.q = q; asking.zstd = zstd; asking.always = always; asking.says = says; asking.before = before;
            l.thread.reset(new LenderThread<S, insideQuestion>(who, [a, ctx]{
                ck(a, a->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                int relaxed = 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */;
                if(a->cuThreadExchangeStreamCaptureMode) a->cuThreadExchangeStreamCaptureMode(&relaxed);
            }));
            uint64_t got = putQuestion();
            // Unread: a piece would serve, but only a read that has nothing left to read from storage. Where the piece holds the read in one part, its bytes
            // are read and the lender is asked once more, with that offer alone. Where the pinned buffer does not hold them all, or the piece, and the
            // read's own way is by the CPU, each part is asked for by itself, see askForPart
            if(!got && who.reason == S::Unread && pieces[0].bytes){
                if(ways[0].parts == 1 && pieces[0].bytes >= ways[0].bytes){
                    ways.resize(1);
                    got = askRead(0, units.size(), 0, ownBatch, batches(1), ways[0].bytes, 1);
                    if(!got && !ahead.tooBig) return 0;
                }
                if(!got && byHost && !shortNow && cutForParts(pieces[0].bytes)){
                    l.answered = Lending::NotVain;
                    l.goesOn = true;
                    return no("asks for each part");
                }
                if(!got) l.answered = l.refusedBy();
                if(!got) return no(ahead.tooBig ? "the pinned buffer does not hold its strips" : !byHost || shortNow ? "a piece fits, read first: not cut for it, its own way is by the GPU" :
                                   "a piece fits, read first: it holds no part of the read");
            }
            if(!got){
                // (neither the program's threads nor a piece that waits for the strips says that there is no memory. What the question took counts all the same)
                l.answered = l.refusedBy();
                return no("nothing lent");
            }
            if(!asking.need.restReads) return got;
            l.answer = answers[(size_t)got - 1];
            l.step = "lent"; l.got = true;
            return got;
        };
        // Runs the read's parts in the block of the way got, or gives the block back and leaves everything as it was. Up to where used is set nothing is
        // queued that touches the block, and none of the read's slots has waited for the caller's stream yet: they wait for the second event, which
        // comes behind whatever the program queued there before it lent the block
        struct InBlock { GpuTiffScratch* scratch = nullptr; bool fill = false, isShort = false, allThisWay = false; Room room; } inBlock;
        auto useBlock = [&](const uint64_t got, const size_t pi = 0){
            typedef GpuTiffScratch S;
            Lending &l = lending;
            l.given = true;
            // (the lender may have taken the block back by now, and then nothing may even look at it)
            if(!l.thread->claim()) return l.back(S::Unused, S::TakenBack);
            testFailure("lent", 0);
            const LentWay &way = ways[(size_t)got - 1];
            const S::Piece &piece = pieces[0];
            if(!piece.base || piece.bytes < way.bytes || (uintptr_t)piece.base % 256) return l.back(S::Unused, S::TooSmall);
            for(const uint64_t off : {(uint64_t)0, way.bytes - 1}){
                const CUdeviceptr at = (CUdeviceptr)(uintptr_t)piece.base + off;
                unsigned int type = 0;
                CUcontext of = nullptr;
                if(a->cuPointerGetAttribute(&type, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, at) || type != 2 /* DEVICE */) return l.back(S::Unused, S::NotGpuMemory);
                try{ of = memoryContext(a, (const void*)(uintptr_t)at); }
                catch(const std::exception&){ return l.back(S::Unused, S::NotGpuMemory); }
                if(of != ctx) return l.back(S::Unused, S::OtherContext);
            }
            if(queuedOn[0] || queuedOn[1]) throw GpuFail("a read asked for memory with work of its own queued: an error in cpp-tiff");
            if(!streamFree(a, s) || a->cuEventRecord(l.events.second, s)) return l.back(S::Unused, S::Capture);
            l.events.now = l.events.second;
            // (the lender holds up the program's other threads now: work that one of them has put on the stream since the question is not waited for)
            if(ahead.there){
                const auto since = std::chrono::steady_clock::now();
                CUresult there;
                while((there = a->cuEventQuery(l.events.second)) == 600 /* CUDA_ERROR_NOT_READY */ && secondsSince(since) < 1e-3){}
                if(there) return l.back(S::Unused, S::Busy);
            }
            // (a part by itself: it is planned already, just as its bytes lie)
            if(partly.on){
                Part &p = parts[pi];
                size_t temp = 0;
                const bool sized = !tempAsk(p, *slots[0], temp);
                const size_t need[4] = {(size_t)p.staging, (size_t)std::max<uint64_t>(p.decoded, 16), workOf(p), temp};
                p.lent = lentPart(need);
                p.lentNeed = p.lent.front + p.lent.rest;
                testFailure("lent", 1);
                lent.set(piece.base, way.bytes - std::min(way.bytes, testHookNumber("lentless", 0) << 10));
                // (known here already, so the block goes back at once: a part larger than the block would get no place in it, see takePart)
                if(!sized || !asRead(p) || lentBlock(&p.lent, 1, true) > lent.room() + 8192){ lent = Lent(); return l.back(S::Unused, S::TooSmall); }
                inBlock.scratch = scratch; inBlock.fill = fill; inBlock.isShort = isShort; inBlock.allThisWay = allThisWay; inBlock.room = room;
                inTurn = true;
            }
            else{
            // (the plan in the block: the parts of the offer it serves)
            const uint64_t was = plannedFor, wasNeed = planNeed, pinnedParts = own.parts;
            inTurn = way.parts <= 2;
            const bool wasCounted = counted;
            counted = blockCounted;
            trying = onlySized = byRows = false;
            plan(c.memTotal.load(), &way.ends);
            testFailure("lent", 1);
            // (for tests, CPPTIFF_GPU_TEST_FAIL=lentless:<KiB>: a block with so much less than its offer)
            lent.set(piece.base, way.bytes - std::min(way.bytes, testHookNumber("lentless", 0) << 10));
            const uint64_t need = planLent();
            if(!need || (need > lent.room() + 8192 && !cutToRoom(lent.room(), 8192, minPart, planLent)) || (ahead.there && (parts.size() != 1 || !asRead(parts[0])))){
                // (its own parts laid out anew: the plan above wrote its places into the units)
                l.back(S::Unused, S::TooSmall);
                inTurn = false;
                lent = Lent();
                byRows = wasByRows;
                counted = wasCounted;
                plan(was);
                room = roomFor();
                if(isShort) planOwn(true);
                own.parts = pinnedParts;
                planNeed = wasNeed;
                return;
            }
            }
            l.used = borrows = true;
            l.went = cpptiff_forecast::Borrow;
            l.onTrial = l.trial;
            askedScratch.base = piece.base;
            askedScratch.bytes = way.bytes;
            askedScratch.fillBlock = true;
            scratch = &askedScratch;
            fill = true;
            isShort = allThisWay = false;
            room = Room();
            tight = inTurn;
            exact = twoAtATime = false;
            tightCap = 0;
            std::memset(slotMost, 0, sizeof slotMost);
            holdNothing();
            testFailure("lent", 2);
        };
        // (part by part: a part's work in its block has ended, its check done: the block goes back, and the read is as it was before it had one)
        auto partBack = [&](){
            typedef GpuTiffScratch S;
            Lending &l = lending;
            l.back(S::Used, S::NoReason);
            l.used = borrows = false;
            partly.lent++;
            l.lentParts++;
            scratch = inBlock.scratch;
            fill = inBlock.fill; isShort = inBlock.isShort; allThisWay = inBlock.allThisWay;
            room = inBlock.room;
            inTurn = tight = exact = false;
            lent = Lent();
            queuedOn[0] = queuedOn[1] = false;
            ahead = ReadAhead();
        };
        struct AskedAll { Lending &l; ~AskedAll(){ l.askedAll(); } };
        if(lending.who && ((isShort && !wholeByCount) || shortNow)){
            const AskedAll askedAll{lending};
            if(shortNow || kept) ownNeed = std::max(planLent(), kept && isShort ? planNeed : 0);
            if(const uint64_t got = lending.second ? 0 : askToLend()) useBlock(got);
            if(!borrows) ahead = ReadAhead();
            // (planned only for the forecast, nobody asked: as if it had not been)
            if(start && !borrows && !pinnedMade) own = Own();
            // (as though it had not asked: the pinned buffers that its own way makes are others)
            if(shortNow && !borrows){
                window = nullptr;
                pinnedMade = pinnedDecodes = pinnedRefused = keepSet = hostRoute = false;
                hostKeep = 0;
                trying = onlySized = tight = exact = false;
                tightCap = 0;
                std::memset(slotMost, 0, sizeof slotMost);
                byRows = wasByRows;
                plan(plannedFor);
            }
        }
        if(isShort) holdNothing();
        if((scratch || kept) && !partly.on) planLent();
        memChanged = memChanged || cold;
        // (the part each slot last took, and the reads in it, for its check)
        long long inSlot[2] = {-1, -1};
        // (where on the GPU each slot's part keeps what its streams' check found; 0 for a part with no stream to check)
        CUdeviceptr checkOf[2] = {0, 0};
        // (and where the statuses of its streams are)
        CUdeviceptr statusOf[2] = {0, 0};
        // (a file whose check failed otherwise than by a strip's status, size or values, see ct_check)
        std::string endFile;
        auto checkSlot = [&](int k){
            if(inSlot[k] < 0) return;
            Slot &sl = *slots[k];
            const auto tw = std::chrono::steady_clock::now();
            auto waitPart = [&](){
                try{ waitFor(a, sl.done, timeout, "read", callerDone); }
                catch(const std::exception &e){
                    lostK[k] = true;
                    lostAny = true;
                    lostWhy = e.what();
                    throw;
                }
            };
            waitPart();
            // (what the check of its streams found is here with the part's work: its copy was queued with it, see below. Only a bad
            // stream's status is copied now, on a stream whose work is done)
            const uint32_t* const found = reinterpret_cast<const uint32_t*>(sl.small);
            bool noReport = false;
            auto copyFound = [&](const uint32_t at, const CUdeviceptr from, const size_t n){
                ck(a, a->cuMemcpyDtoHAsync(sl.small + 4*at, from, n, sl.stream), "cuMemcpyDtoHAsync");
                ck(a, a->cuEventRecord(sl.done, sl.stream), "cuEventRecord");
                const auto ts = std::chrono::steady_clock::now();
                while(a->cuEventQuery(sl.done) == 600 /* CUDA_ERROR_NOT_READY */ && secondsSince(ts) < 100e-6){}
                waitPart();
            };
            if(checkOf[k]){
                // (a stream found bad: whether its data are damaged or nvCOMP wrote nothing about it, see clearNvReports)
                if(found[0] && found[1] != 0xFFFFFFFFu){
                    copyFound(2, statusOf[k] + 4*(uint64_t)found[1], 4);
                    noReport = (int)found[2] == nvNoReport;
                }
            }
            tWait += secondsSince(tw);
            // (its GPU work done: its place in lent memory free for the parts after it)
            lent.give((uint64_t)k + 1);
            const uint32_t bad = checkOf[k] ? found[0] : 0;
            checkOf[k] = 0;
            if(bad){
                // (in a buffer with room what lies behind the end mark is the buffer's own: such a read is made again as for any other bad strip)
                const bool roomy = parts[(size_t)inSlot[k]].roomy, endFailed = bad >> 31 && !roomy;
                if(noReport && !endFailed && strict) throw GpuFail("nvCOMP could not decompress a strip ("+nvReportWhy(nvNoReport, 0, 0)+") (CPPTIFF_GPU_STRICT)");
                if(noReport) noteNoReport();
                // (streams that could not be decompressed whole, or whose check failed: every read of the call is read again on the
                // CPU, whichever part and slot its strips were in)
                for(auto &q : rs) q.cpu = true;
                // (what an error then advises: not for a part with none of nvCOMP's strips, nor where nvCOMP found no memory to run in)
                checkFailed = checkFailed || endFailed || (parts[(size_t)inSlot[k]].endMark && !noReport && !roomy);
                if(endFailed){
                    // (the file whose strip is the last in the part's decode buffer)
                    const Part &p = parts[(size_t)inSlot[k]];
                    size_t last = p.begin;
                    uint64_t at = 0;
                    for(size_t i = p.begin; i < p.end; i++)
                        if((units[i].how == GpuZstd || units[i].how == GpuDeflate) && units[i].decOff >= at){ last = i; at = units[i].decOff; }
                    endFile = rs[units[last].read].r->fileName;
                }
            }
            inSlot[k] = -1;
        };
        // (whether sl's GPU buffers hold part p)
        auto deviceFits = [&](Part &p, const Slot &sl){
            size_t need[4];
            needsOf(p, sl, need);
            return need[0] <= sl.compBytes && need[1] <= sl.decBytes && need[2] <= sl.workBytes && need[3] <= sl.tempBytes;
        };
        // (the decoded strips' buffer, where it is made of the bytes asked, in whole pages of the driver's, 2 MiB: what they hold on top of these is
        // room between the strips and the end mark, since nvCOMP's output is checked before it is used)
        auto decWhole = [](const Part &p){ return p.endMark ? (size_t)2 << 20 : (size_t)0; };
        // (part p's GPU buffers, all of them, before any of its GPU work is queued, see partBuffers: the conditions
        // of partFits, so that a warm read's parts grow none and ask nothing)
        auto reservePart = [&](Part &p, Slot &sl){
            size_t need[4];
            needsOf(p, sl, need);
            for(int i = 0; i < 4; i++) need[i] = std::max<size_t>(need[i], slotMost[&sl == slots[1]][i]);
            // (with room around the decoded strips, where strips had to be followed for want of it)
            if(p.nGpu[Zstd] && !tight && !exact && !scratch) memChanged |= roomAround(a, c, sl, need, nvStartExtra(c, true, p.nGpu[Deflate] > 0), fc, laterDev, callerDone, false);
            const Want w[4] = {{&sl.comp, &sl.compBytes, need[0], grownBytes(need[0], false)},
                               {&sl.dec, &sl.decBytes, need[1], grownBytes(need[1], false), decWhole(p)},
                               {&sl.work, &sl.workBytes, need[2], grownBytes(need[2], false)},
                               {&sl.temp, &sl.tempBytes, need[3], need[3] ? grownBytes(need[3], false) : 0}};
            // (a context's first use of nvCOMP's decompressor: with nvStartNeed free beyond the part's buffers, else
            // the part is short of GPU memory, and nvCOMP's start is not tried: see Ctx::nvZstd)
            memChanged |= reserveDevice(a, c, sl.stream, w, 4, tight, exact, fc, laterDev, laterHost, freedIdle,
                                        nvStartExtra(c, p.nGpu[Zstd] > 0, p.nGpu[Deflate] > 0));
        };
        // (part p's buffers, which must grow in sl, made in turn or taken from a read that has ended, see MakeTurn: only with
        // memory at ease, nothing lent, no call short of memory in the context and nvCOMP started, or not needed. Otherwise
        // the buffers are made with no turn, as without this. Returns whether the read, at ease, still has to make them: its
        // strips are then read once its pinned buffer is made, and its GPU buffers are made after them, so that the turn is
        // the next read's sooner and other reads' buffers are made while this one reads its strips. Not for a read whose parts go through
        // window: a slot's pinned buffer changes places with the others, and window is a slot's)
        auto takeTurn = [&](MakeTurn &making, Part &p, Slot &sl){
            if(window || scratch || tight || exact || waited || turn.held || turn.wanting || !fc.known) return false;
            size_t need[4];
            needsOf(p, sl, need);
            const size_t have[4] = {sl.compBytes, sl.decBytes, sl.workBytes, sl.tempBytes};
            uint64_t grown = 0, all = 0;
            for(int i = 0; i < 4; i++){
                const uint64_t b = need[i] ? grownBytes(need[i], false) : 0;
                all += b;
                if(need[i] > have[i]) grown += b;
            }
            if(!grown || !atEase(c, fc, grown)) return false;
            if(roomWantedNow(c) || c.callsWaiting.load() > 0 || setAsideIn(c)) return false;
            if(nvStartExtra(c, p.nGpu[Zstd] > 0, p.nGpu[Deflate] > 0)) return false;
            const bool taken = making.take(c, sl, (size_t)p.staging, need, pinnedSizeFor((size_t)p.staging), all);
            // (after so long a wait the driver is asked again before the first buffer, see reserveDevice)
            if(making.late) fc.known = false;
            return !taken;
        };
        // (the buffers of the read itself let go, into laterDev: of slot k's parts, for freeOrKeep or makeRoom to free)
        auto dropMine = [&](int k){
            for(int i = 0; i < 4; i++) if(mine[k].p[i]){
                laterDev.push_back((uint64_t)mine[k].p[i]);
                ownMade += mine[k].b[i];
                mine[k].p[i] = 0;
                mine[k].b[i] = 0;
            }
        };
        // (the fronts of the parts from pi on, off the beginning of a block that holds none now: each as big as the biggest of them, two where the block then
        // holds any two neighbours, else one, the part's own, and one part at a time goes there)
        auto placeFronts = [&](const size_t pi){
            if(!lent.has() || !lent.empty()) return;
            uint64_t front = 0;
            std::vector<LentPart> next;
            for(size_t i = pi; i < parts.size() && !tight; i++){
                Part &q = parts[i];
                size_t temp = 0;
                if(tempAsk(q, *slots[i % 2], temp)) return;
                const size_t need[4] = {(size_t)q.staging, (size_t)std::max<uint64_t>(q.decoded, 16), workOf(q), temp};
                next.push_back(lentPart(need));
                front = std::max(front, next.back().front);
            }
            if(next.size() > 1 && lentBlock(next.data(), next.size(), false) <= lent.room() + 8192 && lent.setFronts(2, front)) return;
            lent.setFronts(1, parts[pi].lent.front);
        };
        // Part p's GPU buffers in slot k (bufs[k]), all of them before any of its GPU work is queued (and before its host
        // work, but for takeTurn): with a scratch, laid out in the lent block when they fit it beside the other slot's part; else, with no
        // scratch or keep, the slot's own (reservePart: grown and kept); else the slot's own when they hold the part
        // already; else buffers of the read's own (mine, made as reservePart makes the slot's: a quarter more at ease, of
        // the bytes asked when short; freed at its end). Where no buffer is made, a context's first use of nvCOMP's
        // decompressor still needs its reserve free on the device (a reservation of no buffers: see reserveDevice).
        // Throws NoGpuMemory as reservePart; the place taken is then given back by the caller.
        auto partBuffers = [&](Part &p, Slot &sl, const int k){
            const Lending::Looks looks(lending, fc);
            size_t need[4];
            needsOf(p, sl, need);
            p.lent = lentPart(need);
            p.lentNeed = p.lent.front + p.lent.rest;
            PartBufs &v = bufs[k];
            auto slotView = [&](){
                const CUdeviceptr q[4] = {sl.comp, sl.dec, sl.work, sl.temp};
                const size_t b[4] = {sl.compBytes, sl.decBytes, sl.workBytes, sl.tempBytes};
                for(int i = 0; i < 4; i++){ v.p[i] = q[i]; v.b[i] = b[i]; }
                v.from = 0;
            };
            if(!scratch){
                if(kept) lent.wantPart((uint64_t)k + 1, p.lent);
                reservePart(p, sl);
                slotView();
                return;
            }
            lent.wantPart((uint64_t)k + 1, p.lent);
            // (a block that its lender gave in the middle of the read, still out: nothing is made, asked or freed now, see askToLend)
            const uint64_t extra = borrows ? 0 : nvStartExtra(c, p.nGpu[Zstd] > 0, p.nGpu[Deflate] > 0);
            placeFronts((size_t)(&p - parts.data()));
            CUdeviceptr front = 0, rest = 0;
            if(lent.takePart((uint64_t)k + 1, p.lent, front, rest)){
                placePart(v, front, rest, need);
                // (a read not worth it: the part's own size free too, as one with no scratch needs, so that its caller's
                // memory is not what makes room for the start; not where the block was the device's free memory)
                const uint64_t beside = scratch->fromDevice ? 0 : p.lentNeed;
                if(extra) reserveDevice(a, c, sl.stream, nullptr, 0, tight, exact, fc, laterDev, laterHost, freedIdle, extra, notWorth ? beside : 0);
                // (and one worth it that starts nvCOMP so: those not worth it stay on the CPU after it, see nvOnGivenBack)
                if(extra) nvStartsLent(c, extra + beside);
                return;
            }
            if(borrows) throw NoGpuMemory(p.lentNeed, 0);
            // (keep, or a context marked "cannot tell": the slot's own, grown and kept, as with no scratch. In a marked
            // context nothing is freed (see setAsideIn), so buffers of the read's own would be kept for good at its end,
            // and every such read would make more)
            if(scratch->keep || c.cannotTell.load()){
                reservePart(p, sl);
                slotView();
                return;
            }
            if(deviceFits(p, sl)){
                slotView();
                if(extra) reserveDevice(a, c, sl.stream, nullptr, 0, tight, exact, fc, laterDev, laterHost, freedIdle, extra);
                return;
            }
            PartBufs &m = mine[k];
            const Want w[4] = {{&m.p[0], &m.b[0], need[0], grownBytes(need[0], false)},
                               {&m.p[1], &m.b[1], need[1], grownBytes(need[1], false), decWhole(p)},
                               {&m.p[2], &m.b[2], need[2], grownBytes(need[2], false)},
                               {&m.p[3], &m.b[3], need[3], need[3] ? grownBytes(need[3], false) : 0}};
            memChanged |= reserveDevice(a, c, sl.stream, w, 4, tight, exact, fc, laterDev, laterHost, freedIdle, extra);
            v = m;
        };
        // (part pi, given up in slot k with some of its work queued: that work ended, as nothing of it is to be read, and its
        // place in lent memory given back)
        auto giveUpPart = [&](int k, size_t pi){
            ck(a, a->cuEventRecord(slots[k]->done, slots[k]->stream), "cuEventRecord");
            checkOf[k] = 0;
            inSlot[k] = (long long)pi;
            checkSlot(k);
        };
        // (the part, by its place and its end, queued once more after its kernels found no memory to run in: once a part)
        size_t kernelsPart = ~(size_t)0, kernelsEnd = 0;
        std::chrono::steady_clock::time_point kernelsUntil;
        // (the units from part pi's first on planned again in parts of at most cap bytes; false when part pi is as it was)
        auto cutFrom = [&](size_t pi, uint64_t cap){
            const size_t first = parts[pi].begin, end = parts[pi].end;
            parts.resize(pi);
            byRows = false;
            cutParts(first, std::min(stagingLimit, cap), std::min(partMax, cap));
            return parts[pi].end < end;
        };
        // A part bigger than window, or beside another part under way, goes through it in pieces of at most half of it (a strip bigger than
        // that has all of it): the CPU fills one half while the copy of the other runs. half: its bytes, set once the buffers are made, before the
        // first part. piecesIn: the slot on whose stream the last copy is queued, -1 for none that may still read the buffer; allOfIt: that copy is
        // of a piece in both halves; nextHalf: where the next goes
        int piecesIn = -1, nextHalf = 0;
        bool allOfIt = false;
        uint64_t half = 0;
        auto piecesCopied = [&](){
            if(piecesIn < 0) return;
            const auto tw = std::chrono::steady_clock::now();
            while(a->cuEventQuery(window->copied) == 600 /* CUDA_ERROR_NOT_READY */ && secondsSince(tw) < 100e-6){}
            try{ waitFor(a, window->copied, timeout, "read", callerDone); }
            catch(const std::exception &e){
                lostK[piecesIn] = true;
                lostAny = true;
                lostWhy = e.what();
                throw;
            }
            piecesIn = -1;
            tWait += secondsSince(tw);
        };
        // (where a piece of n bytes is to be put, none of whose bytes a copy still reads: within the buffer that window has now. An error if it
        // were not, before anything is written)
        auto pieceAt = [&](const uint64_t n) -> uint8_t* {
            if(n > half || allOfIt) piecesCopied();
            allOfIt = n > half;
            const uint64_t at = allOfIt ? 0 : nextHalf*half;
            if(!half || at + n > window->hostBytes)
                throw GpuFail("a piece of "+std::to_string(n)+" bytes at "+std::to_string(at)+" is outside the pinned buffer of "+std::to_string(window->hostBytes)+" bytes that it was to go through: an error in cpp-tiff");
            return window->host + at;
        };
        // (before the first of a part's work on slot k's stream: behind the caller's work before the read. Not sooner, so that
        // the looks at the kernels' memory before it run at once, and a read that fails with nothing queued waits for none)
        // (and the part, the partNow-th from 1, is one of those begun)
        uint64_t partNow = 0;
        auto behindCaller = [&](const int k){
            line.begun = std::max(line.begun, partNow);
            if(!queuedOn[k]) ck(a, a->cuStreamWaitEvent(slots[k]->stream, callerDone, 0), "cuStreamWaitEvent");
            queuedOn[k] = true;
        };
        // (the piece copied to the GPU on slot k's stream, once the one before it is there: its half is filled next)
        auto send = [&](const int k, const uint8_t* const from, const CUdeviceptr to, const uint64_t n){
            piecesCopied();
            behindCaller(k);
            piecesIn = k;
            line.borrowed = line.borrowed || bufs[k].from == 1;
            ck(a, a->cuMemcpyHtoDAsync(to, from, n, slots[k]->stream), "cuMemcpyHtoDAsync");
            ck(a, a->cuEventRecord(window->copied, slots[k]->stream), "cuEventRecord");
            if(!allOfIt) nextHalf = 1 - nextHalf;
            nPieces++;
        };
        // The CPU route for a short nvCOMP start (see again): every unit from part pi's first on whose codec has not started
        // in c (zstd's or deflate's decompressor) is decoded on the host, libtiff undoing its predictor and byte order, and
        // the units from part pi on are planned again as a read decoding on the host plans them; parts queued already stay
        bool hostStart = false;
        // (the part, by its place and its end, that was tried again as it was planned after a later shortfall: see again;
        // opened again where the part is planned anew, at the host route and at the call's turn, as the write's)
        size_t againPart = ~(size_t)0, againEnd = 0;
        auto toHostDecode = [&](size_t pi, const bool forStart){
            piecesCopied();
            const bool unstarted = codecUnstarted(parts[pi].begin);
            const bool changed = hostUnits(parts[pi].begin);
            // (the strips decoded now, which the buffer all parts go through need not hold: each part then has its slot's own, which grows)
            if(window && window->hostBytes < oneUnit()) window = nullptr;
            stagingLimit = soloStagingMax = std::min<uint64_t>(partMax, std::max<uint64_t>(keptPinnedCap()/8*3, (uint64_t)64 << 20));
            cutFrom(pi, ~(uint64_t)0);
            againPart = ~(size_t)0;
            tightCap = 0;
            hostStart = true;
            // (the part needs other buffers from here: a read that waited for it already, with its turn, whose start found
            // its room taken once it had its buffers, may wait for it once more. Else it failed for a few MiB that calls
            // begun since held: a read in 5 of 164 processes whose 4 threads read at once with 250 or 270 MiB free.
            // A unit goes to the host once, so the ladder still ends)
            if(changed) waited = false;
            // (what the read reports as needed is this route's from here on, not the GPU route's plan nor what the
            // part that found the start short wanted (Lent::restart): no block gives nvCOMP's start its memory, and a
            // caller told of the GPU route's need asked its allocator, about once a second while the start stayed
            // short, for a block the device could not give: GpuTiffScratch's point 10)
            toldOnHost(unstarted, forStart);
        };
        // The route of a read that finds too little GPU memory: from part pi on every strip is read, or decoded, by the CPU into the
        // slot's pinned buffer, and placed in the output from there: copied, where whole rows are only to be copied (joinedCopies),
        // which leaves the GPU's processors to the program's own work, or by the kernels, reading over the bus. So the parts need no
        // GPU memory at all, for any output and layout. The read's GPU buffers, of no more use to it, and the idle ones are freed now or,
        // beside other calls, as the last of them ends (noMemory): a program finds at least as much free beside such a read and
        // after it as with smaller parts on the GPU
        bool fromPinned = false;
        std::vector<Placed> copies;
        auto toPinned = [&](const size_t pi, const bool startShort){
            const bool unstarted = startShort && codecUnstarted(parts[pi].begin);
            // (all strips go to the CPU here, but in a block only those of the codecs that have not started do: with others in the read, what that takes is told)
            uint64_t inBlock = 0;
            if(unstarted && kept){
                hostUnits(parts[pi].begin);
                if(std::any_of(units.begin() + (std::ptrdiff_t)parts[pi].begin, units.end(), [](const Planned &q){ return q.how == GpuZstd || q.how == GpuDeflate || q.how == GpuLzw; })){
                    stagingLimit = soloStagingMax = std::min<uint64_t>(partMax, std::max<uint64_t>(keptPinnedCap()/8*3, (uint64_t)64 << 20));
                    cutFrom(pi, ~(uint64_t)0);
                    planNeed = 0;
                    planLent();
                    inBlock = planNeed;
                }
            }
            noteReadFromPinned(c);
            hostUnits(parts[pi].begin, nullptr, true);
            packed = true;
            stagingLimit = soloStagingMax = std::min<uint64_t>(partMax, std::max<uint64_t>(keptPinnedCap()/8*3, (uint64_t)64 << 20));
            cutFrom(pi, ~(uint64_t)0);
            againPart = ~(size_t)0;
            tightCap = 0;
            tight = exact = false;
            fromPinned = pinnedRoute = true;
            // (else it is told what a block for the GPU's way takes, also where nvCOMP has started and its start is only counted, see startMark)
            toldOnHost(unstarted, true);
            planNeed = std::max(planNeed, inBlock);
            holdNothing();
            if(freesNow(c)){
                dropDevice(*slots[0], laterDev);
                dropDevice(*slots[1], laterDev);
            }
            // (no part from here on reads a GPU buffer of the read's: 0 is passed for them)
            bufs[0] = bufs[1] = PartBufs();
            { const Lending::Making making(lending); freedIdle = makeRoom(a, c, laterDev, laterHost); }
            fc.known = false;
        };
        // (nothing was lent: the way planned, its strips given their places)
        if(onlySized && !own.cpu) layParts();
        trying = onlySized = false;
        // (chosen before anything is made where the parts as planned have no room, unless the GPU decodes parts of the size that
        // has room faster: see partWorth and planOwn)
        if(((isShort && !wholeByCount) || allThisWay) && !strict && !testHook("shortread", 2)){
            const uint64_t both = start + room.want;
            // (LZW, whose streams the GPU decodes fast enough in any part, goes this way only where even the smallest part has no
            // room, see again; strips stored as they are, or decoded by the CPU anyway, always, as the GPU has nothing to do
            // there. Where the kernels have to place the strips, in MATLAB's layout, tiles, planes or the other byte order, no read
            // does before that, but for zstd and deflate strips of one sample a pixel in MATLAB's layout (see byCpu): kernels that read
            // over the bus hold the GPU for as long as the bus takes, and slowed a program's training steps beside them more than
            // small parts on the GPU did. For tests, CPPTIFF_GPU_TEST_FAIL=shortread:0, every part
            // taken as worth it; :1, none, and every short read goes this way; :2, no read does, as those that lend or run with
            // CPPTIFF_GPU_STRICT=1; :3, every read with no scratch, short of memory or not)
            bool worth = ownWorth && !testHook("shortread", 1) && !allThisWay;
            // (nvCOMP not started here yet: the parts cut at once to what has room beside its start, one in flight, since a part short of
            // that room alone is not cut later, see again; and only a read worth it takes that memory, which stays taken)
            if(worth && start){
                uint64_t all = 0;
                for(const Part &p : parts) all = std::max({all, p.staging, p.decoded - frontOf(p)});
                for(int i = 0; i < 8 && room.one > avail && all > minPart; i++){
                    all = std::max<uint64_t>(minPart, (uint64_t)((double)all*0.95*(double)avail/(double)room.one));
                    cutFrom(0, all);
                    room = roomFor();
                }
                worth = room.one <= avail;
                if(worth){
                    tight = exact = true;
                    tightCap = all;
                    for(const int k : {Zstd, Deflate}) if(late[k]) c.startMark[k].store(0);
                    if(onTrial) trialOver();
                }
            }
            if(partly.on) nParts = parts.size();
            else if(own.made ? own.cpu : allThisWay || testHook("shortread", 1) || (!worth && byCpu)) toPinned(0, start != 0);
            // (nvCOMP not started, or counted so, and this read not to start it: its strips decoded by the CPU, and placed from GPU buffers)
            else if(!worth && start){
                const bool unstarted = codecUnstarted(0);
                if(hostUnits(0, late) && full)
                    noteHostDecodeForMemory(nvStartShortWhy(both, start, has), late[Zstd] && late[Deflate] ? "zstd and deflate" : late[Zstd] ? "zstd" : "deflate");
                plan(plannedFor);
                toldOnHost(unstarted, true);
            }
        }
        // (for tests, asked once for the call, not for each part: see startlost below)
        const bool hookStartLost = testHook("startlost", 0);
        // (for tests, CPPTIFF_GPU_TEST_FAIL=temproom:0: no room, once, for a part's temporary memory, its strips on their way to the GPU)
        bool hookTempRoom = testHook("temproom", 0);
        // After NoGpuMemory for part pi in slot k, none of whose work is queued (but its pieces' copies): returns for the part to be tried again
        // (one part in flight, room made, a smaller part, the other calls' end), or throws the read's error
        auto again = [&](const NoGpuMemory &e, size_t pi, int k, const bool fromBufs = false){
            piecesCopied();
            const bool first = !tight;
            // (what is tried again counts nvCOMP's start in full)
            small.on = false;
            tight = exact = memChanged = true;
            std::memset(slotMost, 0, sizeof slotMost);
            if(!scratch) holdNothing();
            // (the read's parts so far end first, each wait with the read's time limit; makeRoom waits, with that limit too,
            // for what its slots' streams have beside parts, see CallSlots)
            checkSlot(0);
            checkSlot(1);
            // (lent memory: with both slots' work ended the block is empty, and a part it holds goes there, one part in flight;
            // not for a shortfall of nvCOMP's start reserve, which needs memory free on the device, not in the block, nor for
            // the slot's temporary memory grown later, which the block does not hold: tried again there it would fail the
            // same way, for ever)
            if(first) one = k;
            // (in a block its lender gave in the middle of the read: the part alone there, whole, once; then cut to what fits, at most half of it; then the
            // read fails there, and is made once more without it. Nothing is freed, asked or waited for while the block is out)
            if(borrows){
                const Part &p = parts[pi];
                const uint64_t alone = lentBlock(&p.lent, 1, true);
                if(alone && alone <= lent.room() + 8192 && !(againPart == pi && againEnd == p.end)){
                    againPart = pi;
                    againEnd = p.end;
                    return;
                }
                const uint64_t all = std::max(p.staging, p.decoded - frontOf(p));
                uint64_t cap = all/2;
                if(alone > lent.room()) cap = std::min<uint64_t>(cap, (uint64_t)(0.9*(double)all*(double)lent.room()/(double)alone));
                cap = std::max<uint64_t>(cap, minPart);
                if(p.end - p.begin > 1 && all > minPart && cutFrom(pi, cap)){
                    tightCap = tightCap ? std::min(tightCap, cap) : cap;
                    return;
                }
                throw GpuFail(noMemoryText(&c, "read", e.need, 0, false, false, reads.size() > 1, false, 0, false, false, lent.room()));
            }
            // (freeB is 0 only where the driver itself refused a buffer: it gives pages of 2 MiB, where reserveDevice counts bytes, so its last buffers can find
            // no room behind the first. Those made for the part as it was go then, which the part cut smaller would find no room beside: strict reads failed
            // so in a range of free memory above one where they worked. Not with lent memory: there bufs can still point at the slot's, nor in a marked
            // context, where nothing let go is freed)
            if(!e.freeB && !scratch && !c.cannotTell.load()){ dropDevice(*slots[k], laterDev); fc.known = false; }
            if(fromBufs && scratch && !e.extra && parts[pi].lentNeed && parts[pi].lentNeed <= lent.room()) return;
            uint64_t need = e.need, freeB = e.freeB;
            // (a buffer found less room than the figure of the reads before held, or the driver refused it: that is old, and looked at from here on)
            if(e.freeB < foundFree) foundFree = fc.found = 0;
            auto room = [&](){
                { const Lending::Making making(lending); freedIdle = makeRoom(a, c, laterDev, laterHost); }
                fc.known = false;
                freeB = foundFree ? foundFree : askFreeMemory(a, c);
            };
            if(first){
                one = k;
                // (the other slot, if its buffers hold the part: nothing to free or make)
                if(deviceFits(parts[pi], *slots[1 - k])){ one = 1 - k; return; }
                // (room made now, when no other call is under way: the read's own slots' buffers and the idle slots'.
                // While others are, its slots keep theirs: they could only wait in the context's list, and the parts
                // tried again use those that fit)
                if(freesNow(c)){
                    dropDevice(*slots[0], laterDev);
                    dropDevice(*slots[1], laterDev);
                    dropMine(0);
                    dropMine(1);
                }
                room();
                if(!freeB || need <= freeB) return;
            }
            else{
                // (later shortfalls: the other slot, unused once the read is tight, lets its GPU buffers go when frees can
                // be made now, and room is made again, so that a read never fails holding GPU buffers of its own it does
                // not use)
                const Slot &other = *slots[1 - one];
                const PartBufs &otherMine = mine[1 - one];
                const bool dropped = freesNow(c) && (other.comp || other.dec || other.temp || other.work ||
                                                     otherMine.p[0] || otherMine.p[1] || otherMine.p[2] || otherMine.p[3]);
                if(dropped){
                    dropDevice(*slots[1 - one], laterDev);
                    dropMine(1 - one);
                }
                // (past the retry of the read's first shortfall, which stays as it was, the part as it is planned
                // tried again once, not each time: a part the driver refuses although it reports the memory free was
                // tried again as it was each time another call had come and gone between its reservation and here,
                // without limit; once tried again, the part is cut, below. As the write's ladder, and cpp-zarr's)
                if(!freedIdle || dropped){
                    room();
                    if(freedIdle && (!freeB || need <= freeB) && !(againPart == pi && againEnd == parts[pi].end)){
                        againPart = pi;
                        againEnd = parts[pi].end;
                        return;
                    }
                }
            }
            if(!freeB) freeB = askFreeMemory(a, c);
            // (only nvCOMP's start short of room, the part's buffers fitting: smaller parts do not help, the other calls'
            // end may)
            // (a part that fits the block, of a read not worth it: need counts its size on the device all the same, see
            // partBuffers)
            const bool startOnly = e.extra && (need - std::min(need, e.extra) <= freeB ||
                                               (notWorth && parts[pi].lentNeed && parts[pi].lentNeed <= lent.room()));
            // (a smaller part: what the free memory holds of it, at most half)
            // (lent memory counts as room: the part goes in it whole when it fits, else in buffers of the read's own)
            uint64_t roomB = freeB, wantB = need;
            if(scratch && lent.room() > roomB && parts[pi].lentNeed){ roomB = lent.room(); wantB = parts[pi].lentNeed; }
            const uint64_t cap = startOnly ? 0 : smaller(parts[pi], wantB, roomB);
            if(cap && cutFrom(pi, cap)){
                tightCap = tightCap ? std::min(tightCap, cap) : cap;
                return;
            }
            // (even its smallest part has no room: the CPU, quicker than a wait for the buffers that other calls hold. Not for a caller
            // that lends, which is told the sizes and calls once more with no scratch, nor with CPPTIFF_GPU_STRICT)
            if(!scratch && !strict && !fromPinned && !testHook("shortread", 2)){
                toPinned(pi, e.extra != 0);
                return;
            }
            // (its smallest part: once, the other calls under way end first, and their buffers are freed for it; also
            // when its last try could not free them, as the calls then under way may have ended since: the wait then
            // ends at once)
            // (a shortfall that is only nvCOMP's start's waits for no other call unless CPPTIFF_GPU_STRICT is set: below,
            // the CPU route is quicker than a wait of up to its time limit for buffers other calls hold)
            // (a read that has had its turn waits once more for each later part that finds no room: calls that began once its
            // first part had its buffers, and the gate was down, hold what the part needs. With one wait a read, 8 threads'
            // reads of 32 MiB with 130 and 150 MiB free on a TITAN V, nvCOMP started, failed in each of 15 processes, 308 of
            // 2400 reads (with 100, 112 and 180 MiB free none did); the 164 of them looked at failed at their second part,
            // after that wait. Once a part, only for a part after the last one waited for, so that the ladder ends however
            // the parts are planned anew, see RoomTurn::mayWait, and all within one limit, see WaitScope)
            if(turn.mayWait(waited, parts[pi].begin) && (!freedIdle || othersUnderWay(c)) && (!startOnly || strict)){
                waited = true;
                turn.waitedAt = parts[pi].begin;
                // (its slots' GPU buffers let go for the frees that follow its turn; not while a slot of its context is
                // set aside, as nothing would free them then and the read would allocate on top of them)
                if(!setAsideIn(c)){
                    dropDevice(*slots[0], laterDev);
                    dropDevice(*slots[1], laterDev);
                    dropMine(0);
                    dropMine(1);
                }
                { const Lending::Making making(lending); freedIdle = makeRoom(a, c, laterDev, laterHost); }
                fc.known = false;
                if(turn.wait(c, timeout)){
                    // (its turn: room is about to be made, so the units from this part on are planned at the read's
                    // planned limits again, and cut again only if what is freed is still too little)
                    cutFrom(pi, ~(uint64_t)0);
                    againPart = ~(size_t)0;
                    return;
                }
            }
            // (nvCOMP's start short of GPU memory, all room made: (a) a caller that lends, where the device has the start's
            // room but not the call's buffers beside it, gets the sized error, its allocator able to lend those; (c) a
            // strict call fails; (d) else the codecs not started are done on the CPU, from this part on, and for a second
            // calls in c do so without asking: see nvShortFor)
            if(e.extra && !hostStart){
                const uint64_t nowFree = askFreeMemory(a, c);
                // (a caller whose allocators cache nothing is neither answered as one that lends nor asked: point 10; nor is
                // that of a read not worth it: point 12)
                const bool lending = asks && !scratch->keep;
                if(!(lending && nowFree >= e.extra)){
                    // (b) a caller that lends, asked once a codec and context to give its cache back (giveBackKinds): the
                    // sized error with the give-back words; the short second not started, so that the call made once
                    // more asks again
                    bool want[3] = {false, false, false};
                    for(size_t i = parts[pi].begin; i < parts[pi].end; i++){
                        want[0] = want[0] || (units[i].how == GpuZstd && c.nvZstd.load() == NvNotUsed);
                        want[1] = want[1] || (units[i].how == GpuDeflate && c.nvDeflate.load() == NvNotUsed);
                    }
                    // (every call passed lent memory, keep or not: a small call's caller can give its cache back too)
                    const std::string kinds = giveBackKinds(c, asks, want, asks && scratch->tellsGivenBack);
                    if(!kinds.empty()){
                        noMemory = true;
                        throw GpuFail(noMemoryText(&c, "read", need, freeB, freedIdle, false, reads.size() > 1, false, e.extra, false,
                                                   true, lent.room())+giveBackWords(kinds));
                    }
                }
                // (a strict read short for its buffers too, not only the start, gets the sized error below, as before the
                // CPU route; the short second only where the start alone has no room, so that calls with room for it ask)
                if(!(lending && nowFree >= e.extra) && !(strict && !startOnly)){
                    bool z = false, d = false;
                    for(size_t i = parts[pi].begin; i < units.size(); i++){
                        z = z || (units[i].how == GpuZstd && c.nvZstd.load() != NvStarted);
                        d = d || (units[i].how == GpuDeflate && c.nvDeflate.load() != NvStarted);
                    }
                    // (the codecs started meanwhile, by another call: nothing to decode on the host and no short second, the
                    // part tried again, where it no longer needs the start's room)
                    if(!z && !d) return;
                    if(nowFree < e.extra) nvShortFor(c, 1.0, e.extra, nowFree);
                    // (not beside other calls, whose buffers may be what is short: there each read looks, as they may end first)
                    else if(!othersUnderWay(c)) nvBesideFor(c, 1.0, bGpuOut, need, e.extra, nowFree);
                    const std::string why = nvStartShortWhy(need, e.extra, nowFree);
                    if(strict){
                        noMemory = true;
                        throw GpuFail("\""+rs[units[parts[pi].begin].read].r->fileName+"\": its zstd or deflate strips would be decoded on the host, since "+
                                      why+" (CPPTIFF_GPU_STRICT)");
                    }
                    noteHostDecodeForMemory(why, z && d ? "zstd and deflate" : z ? "zstd" : "deflate");
                    toHostDecode(pi, true);
                    return;
                }
            }
            // (a part whose kernels' memory was taken: other code gives its memory back in pieces, and the first of them, with
            // the room of the read's own buffers, can bring that memory back a moment before there is room for the buffers
            // again. Looked for until 0.1 s after the kernels found none, kernelsBack's time in it)
            while(kernelsPart == pi && std::chrono::steady_clock::now() < kernelsUntil){
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                const uint64_t f = askFreeMemory(a, c);
                if(!f || need <= f) return;
            }
            noMemory = true;
            throw GpuFail(noMemoryText(&c, "read", need, freeB, freedIdle, !startOnly, reads.size() > 1, false, e.extra, false,
                                       scratch && !scratch->keep, lent.room()));
        };

        half = window ? window->hostBytes/2/64*64 : 0;
        for(size_t pi = 0; pi < parts.size(); ){
            partNow = pi + 1;
            // (one question a part; after a no the rest goes the read's own way, and nobody is asked again)
            if(partly.on && !borrows){
                {
                    const AskedAll askedAll{lending};
                    if(const uint64_t got = askForPart(pi)) useBlock(got, pi);
                    lending.goesOn = borrows;
                }
                if(!borrows){
                    partly.on = false;
                    if(partly.lent){
                        char why[200];
                        std::snprintf(why, sizeof why, "lent for %zu of %zu parts, then (%s; the rest %.3f ms with 0, %.3f in blocks) ", partly.lent, parts.size(), lending.rest.way == cpptiff_forecast::Borrow ? lending.step : lending.rest.why, lending.rest.zeroMs, lending.rest.lentMs);
                        lending.half = why;
                    }
                    counted = ownCounted;
                    ahead = ReadAhead();
                    toPinned(pi, start != 0);
                }
            }
            const int k = tight ? one : (int)(pi % 2);
            checkSlot(k);
            Slot &sl = *slots[k];
            // (every GPU buffer of the part made before its host work, or after its strips are read (stripsFirst): a part that
            // finds no room is tried again, in smaller parts or after room was made, with none of its GPU work queued)
            // (the entry gate, raised by a turn, let down only once a reservation has made the part's buffers: a call that
            // starts meanwhile waits until then, cpp-zarr's 52f6ff5)
            // (the turn given back before again, which may wait for other calls)
            // (the context's first buffer with room around the decoded strips, made with no turn held: other reads go on meanwhile)
            if(!fromPinned && parts[pi].nGpu[Zstd] && !tight && !exact && !scratch && !turn.held){
                size_t need[4];
                needsOf(parts[pi], sl, need);
                for(int i = 0; i < 4; i++) need[i] = std::max<size_t>(need[i], slotMost[k][i]);
                if(!c.roomTried.load()) memChanged |= roomAround(a, c, sl, need, nvStartExtra(c, true, parts[pi].nGpu[Deflate] > 0), fc, laterDev, callerDone, true);
            }
            MakeTurn making;
            const bool stripsFirst = !fromPinned && takeTurn(making, parts[pi], sl);
            if(!stripsFirst && !fromPinned){
                try{ partBuffers(parts[pi], sl, k); turn.madeRoom(); }
                catch(const NoGpuMemory &e){ making.leave(); lent.give((uint64_t)k + 1); turnDelay(turn); again(e, pi, k, true); continue; }
            }
            // (after the reservation: again plans the parts from pi on anew)
            Part &p = parts[pi];
            bool decodes = false;
            for(size_t i = p.begin; i < p.end && !decodes; i++) decodes = units[i].how == Host && units[i].was == Raw;
            // (a buffer a part decoding on the host grew is marked, one a GPU-decoded part grew not: only the marked
            // ones are let go as a read decoding on the host ends, see freeOrKeep)
            // (with window: from there, whole where it is alone under way and fits, else in pieces. Its GPU buffers are there by now)
            Slot &from = window && !fromPinned && !stripsFirst ? *window : sl;
            const bool inPieces = &from == window && !fromPinned && !stripsFirst && (p.staging > from.hostBytes || (!tight && parts.size() > 1));
            if(!inPieces && p.staging > from.hostBytes){
                // (memChanged left as it is, and the pinned buffers out of partFits: a read that borrows has others than one that does
                // not, and what the library asks and plans must not differ by that, see holdNothing)
                // (refused, as a GPU with nothing free may refuse it: one part in flight from here, in the slot with the bigger pinned
                // buffer, then the part cut in half again and again, down to a strip; the error only where that has none either)
                // (nor does a read that made its pinned buffers as it was found short make others: as if refused, but for a strip
                // that needs more by itself; see pinAsShort. One whose buffers were refused then asks for each part's: it borrows nothing, and
                // held to what it has, down to none, every part would be cut to a strip)
                try{
                    if(pinnedMade && !pinnedRefused && (p.end - p.begin > 1 || slots[1 - k]->hostBytes >= p.staging)) throw NoPinnedMemory("The pinned buffers of a read short of GPU memory stay as they are");
                    const Lending::Making m(lending);
                    growPinnedLater(a, sl.host, sl.hostBytes, p.staging, laterHost, 0, c.cannotTell.load());
                }
                catch(const NoPinnedMemory&){
                    making.leave();
                    lent.give((uint64_t)k + 1);
                    // (or the part in the other slot, whose buffer holds it)
                    if(!tight || slots[1 - k]->hostBytes >= p.staging){
                        checkSlot(1 - k);
                        tight = true;
                        one = slots[1 - k]->hostBytes > sl.hostBytes ? 1 - k : k;
                    }
                    else{
                        // (half of what its strips count in cutParts, where half of its buffers, with the room in front of and behind the strips, is no less than all of them)
                        const uint64_t buffers = std::max(p.staging, p.decoded)/2;
                        uint64_t st = 0, de = 0;
                        for(size_t i = p.begin; i < p.end; i++){
                            const bool onGpu = units[i].how == GpuZstd || units[i].how == GpuDeflate || units[i].how == GpuLzw;
                            st += (onGpu ? units[i].stored : units[i].decoded) + 64;
                            de += onGpu ? roomOf(units[i]) + 64 : 0;
                        }
                        if(p.end - p.begin < 2 || (!cutFrom(pi, buffers) && !cutFrom(pi, std::max(st, de)/2))) throw;
                    }
                    continue;
                }
                sl.hostGrown = decodes;
            }
            making.leave();
            if(&from == window && !inPieces) piecesCopied();
            uint8_t* host = from.host;

            // The stored bytes read, and the units the GPU does not decode decoded, by the host's threads, a thread a
            // run of units (so that its handles move from directory to directory in order)
            const auto tf = std::chrono::steady_clock::now();
            std::unique_ptr<std::atomic<uint8_t>[]> readBad(new std::atomic<uint8_t>[rs.size()]);
            for(size_t i = 0; i < rs.size(); i++) readBad[i] = 0;
            // (what each zstd strip of the part takes of nvCOMP's temporary memory, see zstdWorkNeed: written by the thread that reads it)
            std::vector<uint64_t> stripWork(p.nGpu[Zstd] ? p.end - p.begin : 0);
            if(!keepSet) hostRoute = hostRoute || decodes;
            Tasks tasks = tasksOf(units, p, inPieces ? std::min((uint64_t)4 << 20, half - 64) : (uint64_t)4 << 20);
            // (zstd's frames checked more fully, see zstdFrameOk, for a part in lent memory, or that may go there where its strips are read
            // before its buffers are made. For one in the read's own only the trees' descriptions, as in 1.9.1: following the trees takes
            // 0.4 to 0.8 us each, and a file can have over 100 a MiB)
            const bool trees = stripsFirst ? lent.has() : !fromPinned && bufs[k].from == 1;
            auto fill = [&](const size_t first, const size_t last, uint8_t* const to, const uint64_t at){
                // (the end mark's place, for the room behind each strip: where the strips are read before the part's buffers are made, the least that it will be)
                // (and the room around the slot's own buffer, see roomAround: none around any other, nor where the part's buffer is still to be made)
                const bool made = p.nGpu[Zstd] && !stripsFirst && !fromPinned;
                cpptiff_gpuroom::Room around = made && bufs[k].from == 0 ? roomOf(c, bufs[k].p[1]) : cpptiff_gpuroom::Room{0, 0, 0};
                uint64_t own = made ? bufs[k].b[1] : p.decoded;
                p.roomy = around.own != 0;
                uint64_t end = !p.nGpu[Zstd] ? 0 : stripsFirst ? p.endMark : around.behind ? own + around.behind : endOf(p, bufs[k]);
                // (want: which length of room the strips followed would have needed, 0: none that there is; wanted: the time they took, reckoned. Where such a buffer may be made)
                const bool roomMay = p.nGpu[Zstd] && !scratch && !tight && roomAtMost() > 0;
                int want = 0;
                uint64_t wanted = 0;
                // (what the program waits for: the threads that follow the strips share the time)
                int64_t share = 1;
                auto elapsed = [&]{ return wanted/(uint64_t)share; };
                std::vector<Look> look;
                fillTasks(units, p, tasks, first, last, to, at, decodes, trees, readBad.get(), stripWork, nullptr, {around.front, end}, look);
                if(!look.empty()){
                    auto wants = [&](){
                        want = 0;
                        wanted = 0;
                        if(roomMay) for(const Look &l : look){
                            const cpptiff_zstdcheck::Reach &r = l.allows.reach;
                            const uint64_t at = units[l.i].decOff, past = r.most > own - at ? r.most - (own - at) : 0;
                            const int length = roomLengthFor(r.front > at ? r.front - at : 0, past);
                            if(!length) continue;
                            want = std::max(want, length);
                            // (one thread's; its blocks make 128 KiB each at the most)
                            wanted += 8*r.sequences + 1300*((units[l.i].decoded + 131071)/131072);
                        }
                    };
                    wants();
                    share = std::max<int64_t>(1, std::min<int64_t>(threads, (int64_t)look.size()));
                    // (the room made here, before any is followed and with none of the part's work queued, where following them takes longer than that: the buffer made anew,
                    // the old one freed as the read ends, with the memory for both, for every other part's and for nvCOMP's start, see roomEase. Refused, they are followed)
                    if(want && made && !inPieces && bufs[k].from == 0 && !turn.held && roomNow(c, elapsed())){
                        size_t need[4];
                        needsOf(p, sl, need);
                        const uint64_t extra = nvStartExtra(c, true, p.nGpu[Deflate] > 0);
                        noteFollowed(c, 0, want);
                        if(roomAround(a, c, sl, need, extra, fc, laterDev, callerDone, true, true)){
                            memChanged = true;
                            bufs[k].p[1] = sl.dec;
                            bufs[k].b[1] = own = sl.decBytes;
                            around = roomOf(c, sl.dec);
                            p.roomy = around.own != 0;
                            end = around.behind ? own + around.behind : endOf(p, bufs[k]);
                            look.erase(std::remove_if(look.begin(), look.end(), [&](const Look &l){ return l.allows.reach.staysIn(around.front + units[l.i].decOff, around.front + end); }), look.end());
                            wants();
                            share = std::max<int64_t>(1, std::min<int64_t>(threads, (int64_t)look.size()));
                        }
                    }
                }
                followLooks(units, look, to, at, readBad.get());
                if(want) noteFollowed(c, elapsed(), want);
            };
            // (read before the block was asked for: never a second time while it is out)
            if(ahead.there){
                if(&from != window || inPieces || !asRead(p)) throw GpuFail("the strips of a part were read for another plan than the one it has in the block lent to the read");
                stripWork = ahead.work;
            }
            else if(!inPieces) fill(0, tasks.size(), host, 0);
            else{
                // (in the staging's order, which is the file's where one codec has all the strips; a piece begins at the multiple of 64 before
                // its first strip, so that each is as aligned there as in the staging)
                auto stage = [&](const size_t t){ return units[tasks[t].first].stage; };
                auto ends = [&](const size_t t){ const Planned &q = units[tasks[t].second - 1]; return q.stage + (q.how == Host ? q.decoded : q.stored); };
                auto before = [&](const std::pair<size_t, size_t> &x, const std::pair<size_t, size_t> &y){ return units[x.first].stage < units[y.first].stage; };
                if(!std::is_sorted(tasks.begin(), tasks.end(), before)) std::sort(tasks.begin(), tasks.end(), before);
                for(size_t t = 0, last; t < tasks.size(); t = last){
                    const uint64_t at = stage(t)/64*64;
                    for(last = t + 1; last < tasks.size() && ends(last) - at <= half; ) last++;
                    uint8_t* const to = pieceAt(ends(last - 1) - at);
                    fill(t, last, to, at);
                    send(k, to + (stage(t) - at), bufs[k].p[0] + stage(t), ends(last - 1) - stage(t));
                }
            }
            for(size_t i = 0; i < rs.size(); i++) if(readBad[i]) rs[i].cpu = true;
            // (the reads whose units are all read: their handles closed)
            for(size_t i = p.begin; i < p.end; i++) if(lastUnit[units[i].read] == i) hs.close(units[i].read);
            tFill += secondsSince(tf);
            // (the GPU buffers of a part whose strips came first, see takeTurn. A part that finds no room for them after all is
            // tried again as one short of memory: with no turn, and its strips read again, as its parts may be cut anew.
            // From the read of the strips to their copy to the GPU sl keeps its pinned buffer: its buffers change places in
            // takeTurn alone, before, and a slot in use gives none. For tests, CPPTIFF_GPU_TEST_FAIL=stripsroom:0: no room
            // for them, once; stripsroom:1: nor for the part whole after that, so that it is cut)
            if(stripsFirst){
                try{
                    if(testHook("stripsroom", 0)) throw NoGpuMemory(1, 0);
                    if(testHook("stripsroom", 1)) throw NoGpuMemory((uint64_t)1 << 60, 0);
                    partBuffers(p, sl, k);
                    turn.madeRoom();
                }
                catch(const NoGpuMemory &e){ lent.give((uint64_t)k + 1); turnDelay(turn); again(e, pi, k, true); continue; }
            }

            // The tables: the units (by element size), the predictor's list, nvCOMP's arrays (the part's GPU buffers are
            // there: see reservePart)
            // (streams of reads read on the CPU instead left out of nvCOMP's arrays)
            // (zstdWork: what nvCOMP's temporary memory must hold for the zstd streams among them, see zstdWorkNeed)
            uint32_t nActive[NKinds] = {0, 0, 0};
            // (zstdMost: the strip that takes the most)
            uint64_t zstdWork = 0, zstdMost = 0;
            for(size_t i = p.begin; i < p.end; i++){
                const Planned &q = units[i];
                if(rs[q.read].cpu) continue;
                if(q.how == GpuZstd){
                    // (nvCOMP is never called for a strip whose need was not counted: it would be given too little memory)
                    if(!stripWork[i - p.begin]) throw GpuFail("what a zstd strip takes of nvCOMP's temporary memory was not counted: an error in cpp-tiff");
                    nActive[Zstd]++;
                    zstdWork += stripWork[i - p.begin];
                    zstdMost = std::max(zstdMost, stripWork[i - p.begin]);
                }
                else if(q.how == GpuDeflate) nActive[Deflate]++;
                else if(q.how == GpuLzw) nActive[LzwKind]++;
            }
            // (and the small frames beside them, the last of zstd's: see fillFrame)
            const uint32_t nFill = nActive[Zstd] ? p.nFill : 0;
            nActive[Zstd] += nFill;
            zstdWork += nFill*fillWork;
            const uint32_t nCodecStreams = nActive[Zstd] + nActive[Deflate] + nActive[LzwKind];
            // (nvCOMP's temporary sizes for the streams still active, before anything is queued: the planned sizes when no
            // read of the part went to the CPU; for fewer streams nvCOMP is asked again, and should it ask more than the
            // slot has, the buffer is made now, the part tried again (its host work done again) if there is no room)
            size_t tempMost = 0;
            for(int codec = 0; codec < NCodecs; codec++){
                const uint32_t n = nActive[codec];
                if(!n) continue;
                size_t temp = 0;
                // (a part planned by the count: its buffer as planned, and as many calls as its strips take in it, see below; bigger only for a strip that takes
                // more by itself, and then for good)
                if(codec == Zstd && p.tempNamed){
                    if(zstdMost + 64 > p.tempNeed[Zstd]) p.tempNeed[Zstd] = (size_t)countGiven(zstdMost);
                    if(zstdWork >= zstdCounted){ zstdCounted = zstdWork; zstdNamed = p.tempNamed; zstdAs = zstdCountVersion(a); }
                    tempMost = std::max<size_t>({tempMost, p.tempNeed[Zstd], 16});
                    continue;
                }
                if(p.tempAsked[codec] && n == p.streams(codec)) temp = p.tempNeed[codec];
                else{
                    NvcompOpts o{};
                    if(a->tempSize6[codec]) queuedBeside(sl.stream);
                    const int tr = a->tempSize6[codec] ? a->tempSize6[codec](n, p.maxChunk[codec], o, &temp, p.bytes(codec), sl.stream)
                                                       : a->tempSize5[codec](n, p.maxChunk[codec], o, &temp, p.bytes(codec));
                    if(tr) throw GpuFail("nvCOMP could not size its temporary memory (status "+std::to_string(tr)+")");
                }
                // (zstd's: what its frames take, where that is more; kept in p, for the part tried again)
                if(codec == Zstd){
                    // (for the profile line: the part that needs the most)
                    if(zstdWork >= zstdCounted){ zstdCounted = zstdWork; zstdNamed = temp; zstdAs = zstdCountVersion(a); }
                    temp = zstdWorkNeed(temp, zstdWork);
                    if(n == p.streams(codec)){ p.tempNeed[codec] = temp; p.tempAsked[codec] = true; }
                }
                tempMost = std::max<size_t>({tempMost, temp, 16});
            }
            // (a part whose decompression is a context's first use of a decompressor: one such start at a time in the
            // context (NvStartGuard, held through the decompression below))
            // (for tests, CPPTIFF_GPU_TEST_FAIL=startlost:0: the part's codecs found failed to start, as the call that
            // waited at the guard while another's start failed finds them)
            if(hookStartLost){
                if(nActive[Zstd] > 0 && c.nvZstd.load() == NvNotUsed) c.nvZstd.store(NvCannotStart);
                if(nActive[Deflate] > 0 && c.nvDeflate.load() == NvNotUsed) c.nvDeflate.store(NvCannotStart);
            }
            NvStartGuard startGuard;
            startGuard.take(c, nActive[Zstd] > 0, nActive[Deflate] > 0, false);
            // (a codec of the part whose start failed while this call waited at the guard: nvCOMP is not called, the part
            // and the units after it decoded on the host, as nvcompFor sends the next calls; strict: the read fails)
            {
                const bool zLost = nActive[Zstd] > 0 && c.nvZstd.load() == NvCannotStart;
                const bool dLost = nActive[Deflate] > 0 && c.nvDeflate.load() == NvCannotStart;
                if(zLost || dLost){
                    startGuard.release();
                    lent.give((uint64_t)k + 1);
                    const std::string why = nvCannotStartWhy(zLost ? "zstd decompressor" : "deflate decompressor");
                    if(strict)
                        throw GpuFail("\""+rs[units[p.begin].read].r->fileName+"\": its zstd or deflate strips would be decoded on the host, since "
                                      "nvCOMP is not available ("+why+") (CPPTIFF_GPU_STRICT)");
                    noteNoNvcomp(why, zLost ? "GPU reads on that GPU decode zstd strips" : "GPU reads on that GPU decode deflate strips");
                    toHostDecode(pi, false);
                    continue;
                }
            }
            const uint64_t startExtra = nvStartExtra(c, nActive[Zstd] > 0, nActive[Deflate] > 0);
            // (the slot's own temporary memory grown and kept where its buffers are the slot's, kept (no scratch, or keep),
            // and in a context marked "cannot tell", where the read's own would never be freed; else the read's own, which
            // bufs then takes; the block's place is not grown)
            PartBufs &pb = bufs[k];
            // (told to the caller whether or not the buffer at hand holds it, as the read's own, made a quarter larger, may: the next block then does.
            // A read that its caller passed a scratch without a block is told the same: that caller chooses the next block by it)
            if(scratch || kept){
                const size_t need[4] = {(size_t)p.staging, (size_t)std::max<uint64_t>(p.decoded, 16), workOf(p), tempMost};
                const LentPart all = lentPart(need);
                if(all.front + all.rest > p.lentNeed) lent.wantPart((uint64_t)k + 1, all);
            }
            // (first in the block lent, beside the part's other buffers, where it has the room)
            if(scratch && tempMost > pb.b[3]){
                const uint64_t more = al4k(tempMost) - al4k(pb.b[3]);
                // (for tests, CPPTIFF_GPU_TEST_FAIL=lentgrow:0: a block with no room for that)
                if(pb.from == 1 && pb.b[3] && !hookTempRoom && !testHook("lentgrow", 0) && lent.grow((uint64_t)k + 1, more)){
                    // (the place at the block's end grows at its start: its strips, of which none is there yet, and what follows them begin that much earlier)
                    if(lent.atEnd((uint64_t)k + 1)){ pb.p[1] -= more; pb.p[3] -= more; }
                    pb.b[3] = tempMost;
                }
            }
            // (in a block given in the middle of the read, no room there: several calls of nvCOMP one behind the other in what the part has, see below, each strip
            // of which fits by itself, where the build is one whose need zstdwork.h counts)
            const bool inCalls = borrows && !hookTempRoom && tempMost > pb.b[3] && pb.b[3] && nActive[Zstd] && !nActive[Deflate] && zstdCountVersion(a);
            if(inCalls && (countGiven(zstdMost) > pb.b[3] || testHook("stripfits", 0)))
                throw GpuFail("a strip needs "+std::to_string(countGiven(zstdMost))+" bytes of nvCOMP's temporary memory, more than the "+std::to_string(pb.b[3])+" that its part has in the block lent to the read");
            if((tempMost > pb.b[3] && !inCalls) || hookTempRoom){
                try{
                    if(hookTempRoom){ hookTempRoom = false; throw NoGpuMemory(1, 0); }
                    if(borrows) throw NoGpuMemory(tempMost, 0);
                    const bool own = (pb.from == 0 && (!scratch || scratch->keep)) || c.cannotTell.load();
                    const Want w = own ? Want{&sl.temp, &sl.tempBytes, tempMost, grownBytes(tempMost, false)}
                                       : Want{&mine[k].p[3], &mine[k].b[3], tempMost, grownBytes(tempMost, false)};
                    memChanged |= reserveDevice(a, c, sl.stream, &w, 1, tight, exact, fc, laterDev, laterHost, freedIdle, startExtra);
                    pb.p[3] = *w.p;
                    pb.b[3] = *w.have;
                    turn.madeRoom();
                }
                catch(const NoGpuMemory &e){ startGuard.release(); lent.give((uint64_t)k + 1); turnDelay(turn); again(e, pi, k); continue; }
            }
            // (nvCOMP's calls for the zstd strips of a part planned by the count: how many strips each takes, and the memory it is given, what those were
            // counted to take, never the estimate nor nvCOMP's own figure. One for all where the buffer holds that, else one behind the other in it)
            struct NvCall { uint32_t n; uint64_t bytes; };
            std::vector<NvCall> zstdParts;
            if((p.tempNamed || inCalls) && nActive[Zstd]){
                uint64_t sum = 0;
                uint32_t n = 0;
                auto end = [&](){
                    zstdParts.push_back({n, std::min<uint64_t>(countGiven(sum), pb.b[3])});
                    sum = n = 0;
                };
                for(size_t i = p.begin; i < p.end; i++){
                    if(units[i].how != GpuZstd || rs[units[i].read].cpu) continue;
                    const uint64_t need = stripWork[i - p.begin];
                    if(n && sum + need + 64 > pb.b[3]) end();
                    sum += need;
                    n++;
                }
                // (the small frames one by one as the strips are: with the last of these, and in as many calls more as they need. One fits wherever a strip does: no
                // frame is counted less)
                for(uint32_t i = 0; i < nFill; i++){
                    if(n && sum + fillWork + 64 > pb.b[3]) end();
                    sum += fillWork;
                    n++;
                }
                end();
            }
            // (the pinned buffer kept for a part of one unit: only parts that are queued count, not attempts given up)
            if(!keepSet) hostKeep = std::max(hostKeep, soloPinnedKeep(decodes, p.end - p.begin, p.staging, soloStagingMax, keptPinnedCap()));
            // (of a part in pieces: made beside the buffer, and sent through it)
            std::vector<uint64_t> beside(inPieces ? (size_t)((p.staging - p.unitsAt + 7)/8) : 0);
            uint8_t* const tables = inPieces ? reinterpret_cast<uint8_t*>(beside.data()) : host + p.unitsAt;
            Unit* table = reinterpret_cast<Unit*>(tables);
            uint32_t* list = reinterpret_cast<uint32_t*>(tables + (p.listAt - p.unitsAt));
            uint64_t* arr = reinterpret_cast<uint64_t*>(tables + (p.arraysAt - p.unitsAt));
            uint64_t* inPtr = arr;
            uint64_t* inBytes = arr + nCodecStreams;
            uint64_t* outBytes = arr + 2*nCodecStreams;
            uint64_t* outPtr = arr + 3*nCodecStreams;
            uint64_t* outLeast = arr + 4*nCodecStreams;
            uint32_t esAt[4] = {0, p.esCount[0], p.esCount[0] + p.esCount[1], p.esCount[0] + p.esCount[1] + p.esCount[2]};
            uint32_t esFill[4] = {esAt[0], esAt[1], esAt[2], esAt[3]};
            uint32_t nList = 0, zs = 0, ds = nActive[Zstd], ls = nActive[Zstd] + nActive[Deflate];
            for(size_t i = p.begin; i < p.end; i++){
                Planned &q = units[i];
                Unit u = q.u;
                const bool skip = rs[q.read].cpu;
                if(q.how == GpuZstd || q.how == GpuDeflate || q.how == GpuLzw){
                    u.src = q.decOff;
                    if(!skip){
                        const uint32_t j = q.how == GpuZstd ? zs++ : q.how == GpuDeflate ? ds++ : ls++;
                        const uint64_t skipHead = q.how == GpuDeflate ? 2 : 0, skipTail = q.how == GpuDeflate ? 4 : 0;
                        inPtr[j] = pb.p[0] + q.stage + skipHead;
                        inBytes[j] = q.stored - skipHead - skipTail;
                        outBytes[j] = q.decoded;
                        outPtr[j] = pb.p[1] + q.decOff;
                        outLeast[j] = q.least;
                    }
                }
                else u.src = hostBit | q.stage;
                // (a read the CPU reads instead: its units are placed nowhere)
                if(skip) u.rows = 0;
                const uint32_t at = esFill[esIndex(u.es)]++;
                table[at] = u;
                if(u.predictor == PREDICTOR_HORIZONTAL && !skip) list[nList++] = at;
            }
            if(nFill){
                std::memcpy(tables + (p.fillAt - p.unitsAt), fillFrame, sizeof fillFrame);
                const uint64_t rooms = pb.p[2] + workNeed(nCodecStreams, 0);
                for(uint32_t i = 0; i < nFill; i++, zs++){
                    inPtr[zs] = pb.p[0] + p.fillAt;
                    inBytes[zs] = sizeof fillFrame;
                    outBytes[zs] = outLeast[zs] = fillBytes;
                    outPtr[zs] = rooms + i*fillRoom;
                }
            }
            if(inPieces) for(uint64_t at = 0, n; at < p.staging - p.unitsAt; at += n){
                n = std::min(half, p.staging - p.unitsAt - at);
                uint8_t* const to = pieceAt(n);
                std::memcpy(to, tables + at, n);
                send(k, to, pb.p[0] + p.unitsAt + at, n);
            }

            // The GPU's work: the copy, the decompression and its check, the predictor, the placing (on the slot's stream)
            const CUstream ss = sl.stream;
            // (a context's first use of a decompressor, nvCOMP's start there: its room checked and taken again now, as the
            // memory may have gone since the part's reservation, and the start made, all under the context's room lock,
            // see startRoom. A part that finds it short, nothing of it queued, is tried again as one short of memory)
            RoomLock room;
            try{
                if(startExtra){
                    room.take(c);
                    const bool zstd = nActive[Zstd] > 0 && c.nvZstd.load() == NvNotUsed;
                    const uint64_t start = nvStartNeed(c, zstd);
                    uint64_t f = 0;
                    const int got = startRoom(a, c, ss, zstd, f);
                    if(got != StartReady){
                        room.release();
                        startGuard.release();
                        lent.give((uint64_t)k + 1);
                        if(got == StartShort){
                            turnDelay(turn);
                            again(NoGpuMemory(start, f, start), pi, k);
                            continue;
                        }
                        // (enough reported free, and refused twice, taken by others meanwhile: the CPU route, and the short
                        // second, as where it is short; strict: the read fails)
                        f = std::min(f, start - 1);
                        const std::string why = nvStartShortWhy(start, start, f);
                        if(strict)
                            throw GpuFail("\""+rs[units[p.begin].read].r->fileName+"\": its zstd or deflate strips would be decoded on the host, since "+
                                          why+" (CPPTIFF_GPU_STRICT)");
                        nvShortFor(c, 1.0, start, f);
                        noteHostDecodeForMemory(why, zstd ? "zstd" : "deflate");
                        toHostDecode(pi, true);
                        continue;
                    }
                    slowStartForTests();
                    if(small.on && startsFrom){
                        // (what the count in full has beyond what the start itself takes: 2 MiB, and the memory of kernels that print where that wasn't there. For each
                        // codec that this part starts)
                        const uint64_t base = nvStartBase - ((uint64_t)2 << 20);
                        const uint64_t more = base + (zstd && c.startMemory.load() == StartFree ? nvStartPerSm*(uint64_t)std::max(c.sms, 1) : 0);
                        for(const int codec : {Zstd, Deflate}) if(nActive[codec] > 0 && nvDecState(c, codec).load() == NvNotUsed){
                            c.startMarkUntil[codec].store(startsFrom - std::min(startsFrom, full - std::min(full, more)));
                            c.startMarkLeast[codec].store(~(uint64_t)0 - full);   // (no read yet; no sum of it goes round)
                            c.startMark[codec].store(codec == Zstd ? more : base);
                        }
                    }
                }
                behindCaller(k);
                // (where the kernels read the tables and the strips the CPU decoded: their copy on the GPU, or the pinned buffer itself,
                // whose address the GPU shares, for a part with no GPU memory)
                const CUdeviceptr staged = fromPinned ? (CUdeviceptr)(uintptr_t)host : pb.p[0];
                line.borrowed = line.borrowed || (!fromPinned && pb.from == 1);
                if(!fromPinned && !inPieces) ck(a, a->cuMemcpyHtoDAsync(pb.p[0], host, p.staging, ss), "cuMemcpyHtoDAsync");
                const CUdeviceptr checkAt = pb.p[2], gotAt = pb.p[2] + 64, statusAt = gotAt + alignUp((uint64_t)nCodecStreams*8, 64);
                if(!fromPinned) ckKernel(a, a->cuMemsetD8Async(checkAt, 0, 4, ss), "cuMemsetD8Async");
                // (the first bad stream's index and, after it, what nvCOMP will report of each stream)
                if(!fromPinned) clearNvReports(a, checkAt + 4, nCodecStreams ? (size_t)(statusAt + 4*(uint64_t)nCodecStreams - checkAt - 4) : 4, ss);
                // (for the check of nvCOMP's output)
                uint32_t nMarked = nActive[Zstd] + nActive[Deflate];
                // (at the end of the buffer where that is our own, however big it is, and in lent memory at the end of the part's room)
                CUdeviceptr endMark = !nMarked ? 0 : pb.p[1] + endOf(p, pb);
                uint64_t keyA = 0, keyB = 0;
                if(nMarked){
                    markKeys(keyA, keyB);
                    CUdeviceptr op = pb.p[0] + p.arraysAt + 8*3*(uint64_t)nCodecStreams, ob = pb.p[0] + p.arraysAt + 8*2*(uint64_t)nCodecStreams;
                    void* args[] = {&op, &ob, &nMarked, &endMark, &keyA, &keyB};
                    launch(a, c.mark, std::min<uint32_t>(1024, (nMarked + 255)/256), 1, 256, 1, ss, args);
                }
                uint32_t base = 0;
                for(int codec = 0; codec < NCodecs; codec++) for(size_t call = 0; call < (codec == Zstd && !zstdParts.empty() ? zstdParts.size() : 1); call++){
                    const bool byCount = codec == Zstd && !zstdParts.empty();
                    const uint32_t n = byCount ? zstdParts[call].n : nActive[codec];
                    if(!n) continue;
                    // (nvCOMP's temporary memory: the slot's, which holds what the part's streams ask, see above)
                    const size_t temp = byCount ? (size_t)zstdParts[call].bytes : pb.b[3];
                    NvcompOpts o{};
                    const CUdeviceptr arrays = pb.p[0] + p.arraysAt;
                    auto decompress = [&](){
                        if(testHook("nvsilent", pi)) return 0;
                        return a->decompressAsync[codec](
                            reinterpret_cast<const void* const*>(arrays + 8*(uint64_t)base),
                            reinterpret_cast<const size_t*>(arrays + 8*((uint64_t)nCodecStreams + base)),
                            reinterpret_cast<const size_t*>(arrays + 8*(2*(uint64_t)nCodecStreams + base)),
                            reinterpret_cast<size_t*>(gotAt + 8*(uint64_t)base), n,
                            reinterpret_cast<void*>(pb.p[3]), temp,
                            reinterpret_cast<void* const*>(arrays + 8*(3*(uint64_t)nCodecStreams + base)), o,
                            reinterpret_cast<int*>(statusAt + 4*(uint64_t)base), ss);
                    };
                    // (a context's first decompression is nvCOMP's start there: a CUDA error of it is tried once more, and
                    // then kept as a start that failed, see nvStartRetry)
                    const char* const which = codec == Zstd ? "zstd decompressor" : "deflate decompressor";
                    int dr = decompress();
                    if(nvStartRetry(nvDecState(c, codec), dr, false, which)){
                        dr = decompress();
                        nvStartRetry(nvDecState(c, codec), dr, true, which);
                    }
                    if(codec == Zstd) zstdGiven = std::max<uint64_t>(zstdGiven, temp);
                    if(byCount) zstdCalls = std::max(zstdCalls, call + 1);
                    // (a CUDA error of a decompressor that has started: as a kernel of ours that finds no memory to run in)
                    if(dr == 1000) throw NoKernelMemory("nvCOMP could not start decompressing (status 1000)");
                    if(dr) throw GpuFail("nvCOMP could not start decompressing (status "+std::to_string(dr)+")");
                    // (deflate: each stream's Adler-32 checked, which nvCOMP does not check; see kernels.cu's ct_adler)
                    if(codec == Deflate){
                        CUdeviceptr ip = arrays + 8*(uint64_t)base, ib = arrays + 8*((uint64_t)nCodecStreams + base);
                        CUdeviceptr ob = arrays + 8*(2*(uint64_t)nCodecStreams + base), op = arrays + 8*(3*(uint64_t)nCodecStreams + base);
                        CUdeviceptr badp = checkAt, got = gotAt + 8*(uint64_t)base;
                        uint32_t nn = n;
                        void* args[] = {&ip, &ib, &ob, &op, &nn, &badp, &got};
                        launch(a, c.adler, std::min<uint32_t>(n, 65535), 1, 256, 1, ss, args);
                    }
                    base += n;
                }
                // (nvCOMP's start made: the calls that wait for its guard or for GPU memory go on)
                room.release();
                startGuard.release();
                if(nActive[LzwKind]){
                    const CUdeviceptr arrays = pb.p[0] + p.arraysAt;
                    CUdeviceptr ip = arrays + 8*(uint64_t)base, ib = arrays + 8*((uint64_t)nCodecStreams + base);
                    CUdeviceptr ob = arrays + 8*(2*(uint64_t)nCodecStreams + base), op = arrays + 8*(3*(uint64_t)nCodecStreams + base);
                    CUdeviceptr gp = gotAt + 8*(uint64_t)base, sp = statusAt + 4*(uint64_t)base;
                    uint32_t n = nActive[LzwKind];
                    void* args[] = {&ip, &ib, &ob, &op, &gp, &sp, &n};
                    launch(a, c.lzw, std::min<uint32_t>(n, 65535), 1, 32, 1, ss, args);
                    base += n;
                }
                if(nCodecStreams){
                    CUdeviceptr st = statusAt, got = gotAt, want = pb.p[0] + p.arraysAt + 8*2*(uint64_t)nCodecStreams;
                    CUdeviceptr badp = checkAt, firstp = checkAt + 4;
                    uint32_t n = nCodecStreams;
                    CUdeviceptr op = pb.p[0] + p.arraysAt + 8*3*(uint64_t)nCodecStreams, least = op + 8*(uint64_t)nCodecStreams;
                    void* args[] = {&st, &got, &want, &n, &badp, &firstp, &op, &nMarked, &endMark, &keyA, &keyB, &least};
                    launch(a, c.check, std::min<uint32_t>(1024, (n + 255)/256), 1, 256, 1, ss, args);
                }
                // (what the check found, copied to the host here, behind the decompression and before the placing. Keep it here:
                // queued only once the part's work was seen done, as writes queue their copies (gpuwritetiff.cpp's queueSizes),
                // it slowed a program's own GPU work beside the reads. Training steps beside 4 threads reading 32 MiB zstd files
                // on a TITAN V ran at 0.965 times their speed beside 1.9.1's reads and the reads at 0.974, in 6 of 6 rounds,
                // against 1.001 and 1.000 with the copy here; beside 8 threads reading 128 MiB LZW files the steps ran at 0.969
                // against 0.994. Behind the placing, or with no copy at all (a kernel storing the 8 bytes in host memory), one
                // of the two codecs still lost 3 to 4 %. Why is not known. The price: a program's own small copies to the host can
                // wait for a read's decompression, as in 1.9.1 (beside 4 readers of 32 MiB zstd files 2.5 % of its .item() calls
                // took over 5 ms, up to 40; with the late copy none took over 0.3). No test sees either: measure both before
                // moving it. A part with no stream to check copies nothing)
                if(nCodecStreams) ck(a, a->cuMemcpyDtoHAsync(sl.small, checkAt, 8, ss), "cuMemcpyDtoHAsync");
                checkOf[k] = nCodecStreams ? checkAt : 0;
                statusOf[k] = statusAt;
                // (nothing of a part whose check failed is placed: its reads are done again on the CPU)
                CUdeviceptr unitsDev = staged + p.unitsAt, dec = pb.p[1], hostDev = staged, badDev = nCodecStreams ? checkAt : 0;
                const bool copied = fromPinned && !flipXY && joinedCopies(units, p, rs, copies);
                if(copied) for(const Placed &q : copies) ck(a, a->cuMemcpyHtoDAsync((CUdeviceptr)q.to, host + q.from, (size_t)q.bytes, ss), "cuMemcpyHtoDAsync");
                if(fromPinned){ pinnedParts++; copiedParts += copied; if(copied) nCopies += copies.size(); }
                if(nList && !copied){
                    CUdeviceptr listDev = staged + p.listAt;
                    void* args[] = {&unitsDev, &listDev, &nList, &dec, &hostDev, &badDev};
                    launch(a, c.unpredict, nList, 1, 128, 1, ss, args);
                }
                for(int e = 0; e < 4; e++){
                    uint32_t n = p.esCount[e];
                    if(!n || copied) continue;
                    CUdeviceptr tab = unitsDev + (uint64_t)esAt[e]*sizeof(Unit);
                    void* args[] = {&tab, &n, &dec, &hostDev, &badDev};
                    if(flipXY) launch(a, c.placeF[e], n, std::max<uint32_t>(1, std::min<uint32_t>(p.maxTiles[e], 65535)), 32, 8, ss, args);
                    else launch(a, c.placeC[e], n, std::max<uint32_t>(1, std::min<uint32_t>((p.maxRows[e] + 3)/4, 65535)), 256, 1, ss, args);
                }
                testFailure("part", pi);
                ck(a, a->cuEventRecord(sl.done, ss), "cuEventRecord");
                sl.beside.store(false);
            }
            // (a start of nvCOMP's that failed all the same, as where something outside the library took its room: that codec
            // is done without nvCOMP in this context from now on, and this read goes on as the reads after it do, its strips
            // decoded on the host. The kernels' memory, which such a start can let go of, taken back first, before the lock
            // is let go. Strict: the read fails)
            catch(const NvStartFailed&){
                if(!room.holds()) room.take(c);
                kernelsHere(a, c, ss);
                room.release();
                startGuard.release();
                if(strict) throw;
                giveUpPart(k, pi);
                const bool zLost = nActive[Zstd] > 0 && c.nvZstd.load() == NvCannotStart;
                noteNoNvcomp(nvCannotStartWhy(zLost ? "zstd decompressor" : "deflate decompressor"),
                             zLost ? "GPU reads on that GPU decode zstd strips" : "GPU reads on that GPU decode deflate strips");
                toHostDecode(pi, false);
                continue;
            }
            // (no memory for the kernels to run in, let go and taken: see Ctx::roomM. The read's GPU work ended, its buffers
            // and the idle ones freed where they can be, the kernels' memory is taken back and the part queued once more)
            catch(const NoKernelMemory &e){
                room.release();
                startGuard.release();
                giveUpPart(k, pi);
                checkSlot(1 - k);
                if(borrows) throw NoKernelMemory(kernelsTakenText(e.what()));
                if(kernelsPart == pi && kernelsEnd == parts[pi].end) throw NoKernelMemory(kernelsTakenText(e.what()));
                kernelsPart = pi;
                kernelsEnd = parts[pi].end;
                kernelsUntil = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
                tight = exact = memChanged = true;
                one = k;
                if(freesNow(c)){
                    dropDevice(*slots[0], laterDev);
                    dropDevice(*slots[1], laterDev);
                    dropMine(0);
                    dropMine(1);
                }
                { const Lending::Making making(lending); freedIdle = makeRoom(a, c, laterDev, laterHost); }
                fc.known = false;
                if(!kernelsBack(a, c, ss)) throw NoKernelMemory(kernelsTakenText(e.what()));
                continue;
            }
            inSlot[k] = (long long)pi;
            pi++;
            line.batches++;
            if(partly.on){ checkSlot(k); partBack(); }
        }
        checkSlot(0);
        checkSlot(1);
        ended = true;
        toldShort = ToldShort();
        if(lending.asked){
            lending.busyMs = lending.empty ? 0 : lending.events.busyMs();
            if(!lending.empty && lending.busyMs >= 0) c.lend.look.behind(lending.busyMs);
            lending.workMs = 1e3*secondsSince(caller.start);
            lending.asTold = (borrows || partly.on || (!partly.lent && pinnedRoute == lending.answer.zeroOnCpu)) && !hostStart && std::none_of(rs.begin(), rs.end(), [](const ReadState &q){ return q.cpu; });
            lending.halfLent = !lending.half.empty() && !hostStart && std::none_of(rs.begin(), rs.end(), [](const ReadState &q){ return q.cpu; });
            // (for tests, CPPTIFF_GPU_TEST_FAIL=memory:0: no file lies in a memory folder; memory:1: all do)
            if((lending.asTold || lending.halfLent) && lending.storage.slept)
                lending.storage.inMemory = !testHook("memory", 0) && (testHook("memory", 1) || std::all_of(rs.begin(), rs.end(), [](const ReadState &q){ return inMemoryFolder(q.r->fileName.c_str()); }));
        }

        // The reads the GPU path did not take, read on the CPU and copied (after the GPU's work, which may have
        // written parts of them), each by the CPU reader with handles of its own
        hs.closeAll();
        // (a block goes back before the CPU reads a file: nothing of the read is in it any more, and the read's own copies need none of it)
        if(std::any_of(rs.begin(), rs.end(), [](const ReadState &q){ return q.cpu; })) lending.back(GpuTiffScratch::Used, GpuTiffScratch::NoReason);
        t0 = std::chrono::steady_clock::now();
        for(auto &q : rs){
            if(!q.cpu) continue;
            if(noCpu) throw Fail("\""+q.r->fileName+"\" would have been read on the CPU (CPPTIFF_GPU_TEST_NO_CPU)");
            nCpu++;
            std::vector<uint8_t> buf(q.bytes);
            std::vector<uint64_t> zr;
            if(q.r->zRange.size()) zr = {q.start, q.start + q.z};
            if(!readTiffParallelInfo(q.r->fileName.c_str(), q.info, buf.data(), flipXY ? 1 : 0, zr))
                {
                std::string why;
                why = "File \""+q.r->fileName+"\" could not be read"+(readTiffRefusal(q.r->fileName.c_str(), q.info, why, zr) ? ": "+why : "");
                if(checkFailed) why += (why.back() == '.' ? " The file " : ". The file ")+std::string("is damaged. ")+startAnewText;
                throw Fail(why);
            }
            callerCopy = true;
            // (a copy the driver refuses (cuMemcpyHtoDAsync fails: as when a capture began on the caller's stream during
            // the read, 900 or 906, or out is not valid) queued nothing, and the earlier copies were each waited for, so
            // nothing of the call is queued: a plain error. A wait that fails (cuStreamSynchronize, any error, 900-907
            // included) may leave the copy running into out (queued before a capture began on that stream; other
            // errors there are sticky): the call's error says its work may still run, with no slot set aside for it, and
            // gpuReadTiff marks its context cannot tell, see CallMark. For tests, CPPTIFF_GPU_TEST_FAIL=callercopyq:0
            // (the copy refused) and callercopy:0 (the wait failed))
            CUresult rc = testHook("callercopyq", 0) ? (CUresult)1 /* CUDA_ERROR_INVALID_VALUE */
                                                     : a->cuMemcpyHtoDAsync((CUdeviceptr)(uintptr_t)q.r->out, buf.data(), q.bytes, s);
            ck(a, rc, "cuMemcpyHtoDAsync");
            rc = a->cuStreamSynchronize(s);
            if(!rc && testHook("callercopy", 0)) rc = 999 /* CUDA_ERROR_UNKNOWN */;
            if(rc){
                lostAny = true;
                lostWhy = unconfirmedText("read", "cuStreamSynchronize: "+errorText(a, rc), true);
                throw GpuFail(lostWhy);
            }
        }
        if(!endFile.empty())
            throw GpuFail("The GPU decoder failed on \""+endFile+"\""+(rs.size() > 1 ? " or another file of this call. " : ". ")+startAnewText);
        tCpu = secondsSince(t0);
        tAll = secondsSince(caller.start);
        // (what its slots hold, for CPPTIFF_GPU_PROFILE's lent part: before they are given back)
        if((scratch || kept) && profile)
            for(const Slot* sl : slots) slotsHold += sl->compBytes + sl->decBytes + sl->workBytes + sl->tempBytes;
        done = true;
    }
    catch(const NoGpuMemory &e){
        // (GPU memory for something other than a part's buffers before its work is queued, which smaller parts do not
        // help with: none is expected, as every reservation is tried again where it is made. Give has run, with
        // noMemory unset: such a read keeps its buffers, as any other failed read does)
        // (or for the context's own setup, before the read was counted in it: see context)
        errString = gpuText(!entered ? noContextText("read", e.freeB, reads.size() > 1, (scratch && !scratch->nothingCached) || (kept && !kept->nothingCached))
                                     : noMemoryText(entered, "read", e.need, e.freeB, false, false, reads.size() > 1, false, e.extra, false,
                                                    scratch && !scratch->keep, lent.room()));
    }
    catch(const Fail &e){
        errString = e.what();
    }
    catch(const std::bad_alloc&){
        errString = "Not enough host memory for the GPU read";
    }
    catch(const std::exception &e){
        errString = std::string("GPU read: ")+e.what();
    }
    CPPTIFF_RETHROW_FORCED_UNWIND
    catch(...){
        // (nothing else is thrown, but should something be, its error still says first that GPU work may still write
        // into the outputs, below, rather than the exception leaving the call without that)
        errString = "GPU read: an unknown exception";
    }
    lending.ownRan = lending.used && !lending.second ? 0 : nParts - std::min(nParts, partsLent);
    lending.ranCpu = pinnedRoute;
    if(done){
        // (the profile line: nothing it needs, as host memory for its text, may fail a read that worked)
        if(profile) try{
            uint64_t heldDevice = 0, heldPinned = 0;
            if(entered) heldBytes(*entered, heldDevice, heldPinned);
            std::fprintf(stderr, "cpp-tiff GPU read: %zu reads in %zu parts; %.1f MB stored as is, %.1f MB for nvCOMP (%.1f MB decoded), "
                         "%.1f MB for the GPU's LZW decoder (%.1f MB decoded), %.1f MB decoded on the host; %zu read on the CPU instead. "
                         "Info %.3f s, plan %.3f s, host reads and decoding %.3f s, waiting for the GPU %.3f s, CPU reads %.3f s; %.3f s in "
                         "all; parts of at most %llu bytes (free memory %llu bytes, %s); %llu free-memory queries so far, parts planned %zu times; the library's buffers: %llu bytes "
                         "of GPU memory, %llu pinned%s%s%s%s\n", reads.size(),
                         nParts, bRaw/1e6, bGpu/1e6, bGpuOut/1e6, bLzw/1e6, bLzwOut/1e6, bHost/1e6, (size_t)nCpu, tInfo, tPlan, tFill,
                         tWait, tCpu, tAll, (unsigned long long)partLimit, (unsigned long long)freeUsed, freeHow,
                         (unsigned long long)freeMemoryAsked(), nPlans, (unsigned long long)heldDevice, (unsigned long long)heldPinned,
                         tight ? " | short of GPU memory: one part at a time, in smaller parts where needed"
                               : twoAtATime ? " | short of GPU memory: two parts at a time" : byCountWhole ? " | room by the count of its zstd strips: buffers of the bytes asked" : exact ? " | no room for a quarter more: buffers of the bytes asked" : "",
                         tight && tightCap ? (" (down to "+std::to_string(tightCap)+" bytes)").c_str() : "",
                         (std::string(tGate > 0 ? (" | waited "+std::to_string(tGate).substr(0, 5)+" s at entry for a call short of GPU memory").c_str() : "")+
                          (startShortAny ? " | nvCOMP's start short of GPU memory: its strips decoded on the host" : "")+
                          (checkFailed ? " | a check of nvCOMP "+a->nvcompVersion+"'s output failed" : "")+
                          (zstdGiven ? " | nvCOMP's memory for zstd: "+std::to_string(zstdNamed)+" bytes named, "+std::to_string(zstdCounted)+" counted ("+
                                       (zstdAs ? "as version "+std::to_string(zstdAs) : std::string("carefully"))+"), up to "+std::to_string(zstdGiven)+" given"+
                                       (zstdCalls ? " a call, planned by the count, up to "+std::to_string(zstdCalls)+" calls a part" : std::string()) : std::string())+
                          (nPieces ? " | through pinned memory in "+std::to_string(nPieces)+" pieces" : std::string())+
                          (pinnedRoute ? std::string(" | short of GPU memory: strips decoded on the host and placed from pinned memory, no GPU buffers (")+std::to_string(pinnedParts)+" parts, "+
                                        std::to_string(copiedParts)+" by "+std::to_string(nCopies)+" copies, the others by the kernels)" : std::string())).c_str(),
                         lentProfile(scratch ? scratch : kept, lent, std::max(planNeed, lent.needed), ownMade, slotsHold).c_str());
        } catch(...){}
        return 0;
    }
    // (GPU work that may still write into the outputs: said first, whatever the error was; a failure of the GPU path
    // starts with CPPTIFF_GPU_ERROR_PREFIX)
    try{ errString = gpuCallError(errString, lostWhy, lostAny, "read"); }
    // (gpuCallError failing, for want of host memory: the words that the work may still run only where slots were set
    // aside or the error said so already, else a plain error, so that no context is marked cannot tell for this; where
    // even those words cannot be made and the work may still run, the exception leaves the read, which gpuReadTiff
    // marks, see CallMark)
    catch(...){
        const bool may = lostAny || saysWorkMayRun(errString);
        try{
            errString = may ? gpuText("could not confirm that the GPU finished this read; its work may still write into out")
                            : std::string("GPU read: an error whose text could not be made");
        }
        catch(...){
            if(may) throw;
            errString.clear();
        }
    }
    return 1;
}

// CPPTIFF_GPU_PROFILE's second line: once a call, whatever became of it, behind the frees at its end, with the number of the thread that called
static void printLine(const ReadLine &l, const size_t reads, const Caller &caller){
    if(!profileOn() || !reads || l.handed) return;
    char why[128] = "not asked", also[40] = "";
    if(l.counted) std::snprintf(also, sizeof also, "%llu counted, ", (unsigned long long)(l.countWants >> 20));
    char late[160] = "";
    static std::atomic<bool> told{false};
    if(l.lateMs > 0) std::snprintf(late, sizeof late, ", started nvCOMP for later reads in %.1f ms", l.lateMs);
    else if(l.lateNot && !told.exchange(true)) std::snprintf(late, sizeof late, ", could not start nvCOMP for later reads: %s", l.lateNot);
    if(l.asked) std::snprintf(why, sizeof why, "wants %llu MiB, %s%llu MiB free", (unsigned long long)(l.wants >> 20), also, (unsigned long long)(l.freeB >> 20));
    std::fprintf(stderr, "cpptiff GPU memory: short: %s (%s), borrowed: %s, batches: %llu, thread %llu%s\n", l.isShort ? "yes" : "no", why, l.again ? "yes, again" : l.borrowed ? "yes" : "no",
                 (unsigned long long)l.batches, (unsigned long long)caller.thread, late);
}

// nvCOMP started at the end of a read that went by the CPU for want of memory and that the forecast says would have borrowed, so that later ones can: a read borrows only once nvCOMP has
// started, and a program whose short reads all go by the CPU never starts it. Only with nothing set (CPPTIFF_GPU_LEND). The read is complete, its slots and buffers given back, its times
// told. In this order, the cheapest first: what it may cost, see LateAccount; a look whether one of the program's allocators has idle, in one piece, the block that the read would have had and
// what the start takes, so that the program loses no memory by it; whether the GPU has nothing to do, now and as the last read that looked ended; and the start, with the room it needs shown
// to be there (startToLend). Returns what became of it in a few words, null where this read had no part in it
static const char* lateStart(Lending &l, const Caller &caller, const CUstream s, ReadLine &line){
    typedef GpuTiffScratch S;
    if(!l.toStart || l.wanted.empty() || !l.c) return nullptr;
    Ctx &c = *l.c;
    LendKept &kept = c.lend;
    const Api* const a = l.events.a;
    const auto no = [&](const char* const why){ kept.wasFree.store(false); return why; };
    // (a read refused by the account looks at nothing: it says nothing against what the last look found. Where a read takes less than about 50 looks, the one after a look mostly is refused, for what that look took)
    if(!kept.late.mayStart(kept.late.risk(l.answer, l.constants))) return "not enough time spent in such reads yet";
    if(c.hadLost.load() || c.cannotTell.load() || c.startRefused.load() || c.nvZstd.load() != NvNotUsed || nvShortNow(c)) return no("not here, or not now");
    bool trying = false;
    if(othersUnderWay(c) || !kept.trying.compare_exchange_strong(trying, true)) return no("another call is under way");
    struct Tried {
        LendKept &k;
        const std::chrono::steady_clock::time_point from;
        ~Tried(){ k.late.tried(1e3*secondsSince(from)); k.trying.store(false); }
    } tried{kept, std::chrono::steady_clock::now()};
    try{
        const CaptureRelaxed relaxed(a);
        const CtxScope scope(a, l.events.ctx);
        CallInFlight inFlight;
        if(&context(a, l.events.ctx) != &c) return no("the context was reset");
        inFlight.enter(c);
        // (again, with this one counted: above, one other call goes unseen, as the read's own no longer counts. Loading the modules would wait for its work, with no limit)
        if(othersUnderWay(c)) return no("another call is under way");
        if(!streamFree(a, s)) return no("a capture");
        const uint64_t takes = startToLendTakes(c);
        // (the look: with each offer what the start takes beside it. Unread: a piece would serve)
        for(S::Offer &o : l.wanted) o.bytes += takes;
        S::Need need;
        std::memset(&need, 0, sizeof need);
        need.size = sizeof need; need.stream = s; need.context = l.events.ctx; need.callerContext = caller.facts.context;
        need.offers = l.wanted.data(); need.count = l.wanted.size(); need.restReads = l.wantedParts; need.onlyLook = 1; need.zeroMs = l.answer.zeroMs;
        S::Piece pieces[8];
        uint64_t got = 0;
        {
            const CUcontext ctx = l.events.ctx;
            LenderThread<S, insideQuestion> thread(*l.who, [a, ctx]{
                ck(a, a->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                int mode = 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */;
                if(a->cuThreadExchangeStreamCaptureMode) a->cuThreadExchangeStreamCaptureMode(&mode);
            });
            got = thread.lend(need, pieces);
        }
        if(!got && !(l.who->reason == S::Unread && pieces[0].bytes >= l.wanted.back().bytes)){
            const double ms = 1e3*secondsSince(tried.from);
            if(l.who->reason == S::OthersRun) kept.othersRun(l.who->kind, l.decoded, ms, ms);
            else kept.inVain(l.who->kind, l.decoded, ms, ms, std::chrono::duration_cast<std::chrono::nanoseconds>(tried.from.time_since_epoch()).count());
            return no("nothing idle that holds the block and the start");
        }
        if(const char* const busy = gpuFreeFor(a, c, s)) return no(busy);
        if(!kept.wasFree.exchange(true)) return "the GPU is free";
        bool started = false;
        const auto from = std::chrono::steady_clock::now();
        const char* const why = startToLend(a, c, c.mostOwn.load(), gpuTimeout(30.0), started);
        if(started) line.lateMs = 1e3*secondsSince(from);
        else if(c.nvZstd.load() != NvStarted && why && std::strncmp(why, "another call", 12)) line.lateNot = why;
        return started ? "started" : no(why ? why : "not started");
    }
    catch(const std::exception&){ return no("it failed"); }
}

// A call with what its caller's thread noted (gpuReadTiff), on that thread or on the one it is handed to in a child made by fork()
static uint8_t readRun(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threadsGiven,
                       std::string &errString, GpuTiffScratch* scratch, const Caller &caller){
    // (the test hooks read once for the call, see HookScope)
    const HookScope hookScope;
    // (one limit for all its waits for other calls, see WaitScope)
    const WaitScope waitScope;
    ReadLine line;
    Lending lending;
    if(scratch){ scratch->needed = 0; scratch->used = 0; scratch->least = 0; scratch->startShort = scratch->isShort = false; scratch->pinning = 0; }
    GpuTiffScratch::Lender* const lender = lenderOf(scratch);
    if(lender){
        lender->state = GpuTiffScratch::NotAsked;
        lender->reason = borrowSwitch() == BorrowNever ? GpuTiffScratch::Off : GpuTiffScratch::NoReason;
        lender->ownBatches = lender->batches = 0;
        lender->askMs = lender->backMs = 0;
    }
    // One run of the body. What it lent goes back before what outlives the run goes (RunKeeps), on every way out: here by how the run ended, and by the
    // guard where an exception leaves it. once more: whether the read is to be made again without a block, since it failed in one, or before it used
    // the one it had, and nothing of it may still run; never where the block was back already: that error is the read's own
    bool onceMore = false;
    const auto run = [&]() -> uint8_t {
        typedef GpuTiffScratch S;
        lending.runs++;
        CallMark mk;
        RunKeeps keeps;
        struct Guard { Lending &l; ~Guard(){ l.back(l.used ? S::MayRun : S::Unused, S::NoReason); } } guard{lending};
        uint8_t r = 1;
        try{
            r = readBody(reads, flipXY, stream, threadsGiven, errString, scratch, mk, caller, line, lending, keeps);
            // (for tests, CPPTIFF_GPU_TEST_FAIL=escape:0: an exception out of the read once its context is known)
            if(mk.ctx && testHook("escape", 0)) throw std::runtime_error("a failure for tests (CPPTIFF_GPU_TEST_FAIL=escape:0)");
        }
        catch(...){
            markEscaped(mk);
            printLine(line, reads.size(), caller);
            throw;
        }
        markUntold(mk, r, errString);
        if(!lending.out()) return r;
        const bool mayRun = r && (lending.mayRun || mk.setAside > 0 || saysWorkMayRun(errString));
        onceMore = r && !mayRun;
        if(onceMore) lending.failedMs = 1e3*secondsSince(caller.start);
        lending.back(!lending.used ? S::Unused : !r ? S::Used : mayRun ? S::MayRun : S::Again, S::NoReason);
        return r;
    };
    uint8_t r = run();
    bool failedOnce = false;
    if(onceMore){
        // (the same events on the caller's stream, the same limit for its waits, no question)
        failedOnce = true;
        line = ReadLine();
        lending.second = true;
        if(scratch){ scratch->needed = 0; scratch->used = 0; scratch->startShort = false; }
        r = run();
        line.again = lending.used;
    }
    if(lending.who){
        lending.endMs = 1e3*secondsSince(caller.start);
        if(lending.c && lending.decoded > 0){
            std::atomic<bool> &failed = lending.c->lend.failed(lending.who->kind, lending.decoded);
            if(!r && !lending.used && !lending.lentParts) failed.store(false);
            else if(lending.saidFits && errString.find("Not enough GPU memory") != std::string::npos) failed.store(true);
        }
        const char* const taught = lending.teach(r != 0, failedOnce);
        // (said once a process: why reads that may borrow go by the forecast's own numbers here for good)
        static std::atomic<bool> told{false};
        if(profileOn() && !StorageSeen::counted() && !told.exchange(true))
            std::fprintf(stderr, "cpp-tiff GPU read: the times of reads are not learnt from: this system does not count how often a thread waits\n");
        if((!r && !failedOnce) || lending.asked) lending.bookLate(taught == nullptr);
        const char* const start = r || failedOnce ? nullptr : lateStart(lending, caller, (CUstream)stream, line);
        if(testHook("lendsays", 0)) lending.say(taught, start);
    }
    if(lender && !line.handed){ lender->ownBatches = line.ownParts; lender->batches = line.begun; }
    printLine(line, reads.size(), caller);
    return r;
}

CPPTIFF_API uint8_t gpuReadTiff(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threadsGiven,
                    std::string &errString, GpuTiffScratch* scratch, const std::vector<uint64_t>* outBytes){
    Caller caller;
    caller.outBytes = outBytes;
    caller.start = std::chrono::steady_clock::now();
    caller.thread = threadNumber();
    // (the context only for a read with a lender: asking for it needs the driver, which such a read loads anyway)
    if(lenderOf(scratch) && !reads.empty()) caller.facts = CallerFacts::here([]() -> void* {
        const Api* a = apiLoadedHere();
        if(!a) a = api(nullptr);
        CUcontext c = nullptr;
        return a && !a->cuCtxGetCurrent(&c) ? (void*)c : nullptr;
    });
    return readRun(reads, flipXY, stream, threadsGiven, errString, scratch, caller);
}
