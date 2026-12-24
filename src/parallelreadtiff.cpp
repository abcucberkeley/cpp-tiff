#include <cstdint>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <atomic>
#include <memory>
#include <algorithm>
#include <limits.h>
#include <omp.h>
#include "tiffio.h"
#include "../src/helperfunctions.h"
#include "forksafety.h"
#include "lzwdecode.h"
#include "pathutil.h"
#ifdef CPPTIFF_READS_WITHOUT_MAP
#include <fcntl.h>
#include <unistd.h>
#endif
#include "tiffdirs.h"
#include "stripdecode.h"
#include "apiexport.h"

// RAII for libtiff handles: TIFFClose runs on every exit path, so the worker
// functions don't carry a naked TIFF* with a manual close. (C++11: no make_unique.)
struct TiffCloser { void operator()(TIFF* t) const noexcept { if(t) TIFFClose(t); } };
using TiffPtr = std::unique_ptr<TIFF, TiffCloser>;

// Where a read's slices go: slice k of the read (0 is its first) at slices[k], each a slice's bytes in the read's
// layout, or, with slices null, at base + k slices' bytes, one contiguous output. A reader takes the slice's
// address once per strip, run of strips or tile and writes into it as into slice 0 of a contiguous output, so the
// two are one code path (readTiffParallelInfo's per-slice form gives each slice an array of its own: a Java or
// MATLAB array a slice, for one, with no copy from one big buffer).
struct SliceOut {
    void* base;
    void* const* slices;
    uint8_t* at(uint64_t k, uint64_t sliceBytes) const {
        return slices ? static_cast<uint8_t*>(slices[k]) : static_cast<uint8_t*>(base) + k*sliceBytes;
    }
};


// Cache-blocked x/y transpose of one decoded strip into the column-major
// (MATLAB) output. The decoded strip `buf` is row-major (buf[j + k*x]); the
// output is column-major (out[j*y + (k+rowOff) + sliceOff]). A plain nested
// loop has a large stride (x or y) on whichever array is innermost, so one
// array is streamed through cache one element per line. Tiling by TILE keeps a
// TILE x TILE block of BOTH arrays resident, turning the strided accesses into
// cache hits. j = output column (input x), k = output row within strip (input y).
template <typename T>
static inline void flipTransposeStrip(T* out, const T* buf, int64_t x, int64_t y,
                                      int64_t stripRows, int64_t rowOff, int64_t sliceOff) {
    constexpr int64_t TILE = 128;
    for (int64_t jt = 0; jt < x; jt += TILE) {
        const int64_t jEnd = (jt + TILE < x) ? jt + TILE : x;
        for (int64_t kt = 0; kt < stripRows; kt += TILE) {
            const int64_t kEnd = (kt + TILE < stripRows) ? kt + TILE : stripRows;
            for (int64_t j = jt; j < jEnd; j++) {
                T* o = out + (j * y) + rowOff + sliceOff;   // contiguous in k
                const T* b = buf + j;                       // strided in k (step x)
                for (int64_t k = kt; k < kEnd; k++) o[k] = b[k * x];
            }
        }
    }
}

// 8- and 16-bit RGB: for each block of JB pixels, KB rows at a time are copied
// from the chunky rows (contiguous reads) into a small local block, which is
// then written out as 128 bytes of consecutive rows per output column. Reading
// one sample at a time straight down a column instead stepped 6 KB per read for
// 2048-pixel 8-bit RGB rows, and how fast that ran depended on where the loop
// landed in the library (5-7% between builds); blocked, those reads are
// 1.03-1.25x faster than before. For 32- and 64-bit samples it was no faster,
// and 8-bit RGBA reads with every core busy were 20% slower.
template <typename T, int S>
static void flipTransposeStripColor(T* out, const T* buf, int64_t x, int64_t y,
                                    int64_t stripRows, int64_t rowOff, int64_t sliceOff) {
    constexpr int64_t KB = 128 / (int64_t)sizeof(T), JB = 16;
    T block[S][JB][KB];
    const int64_t plane = x * y, inRow = x * S;
    for (int64_t jt = 0; jt < x; jt += JB) {
        const int64_t jn = (jt + JB < x) ? JB : x - jt;
        for (int64_t kt = 0; kt < stripRows; kt += KB) {
            const int64_t kn = (kt + KB < stripRows) ? KB : stripRows - kt;
            for (int64_t k = 0; k < kn; k++) {
                const T* row = buf + (kt + k) * inRow + jt * S;
                for (int64_t j = 0; j < jn; j++)
                    for (int s = 0; s < S; s++) block[s][j][k] = row[j * S + s];
            }
            for (int s = 0; s < S; s++)
                for (int64_t j = 0; j < jn; j++)
                    memcpy(out + sliceOff + s * plane + (jt + j) * y + rowOff + kt, block[s][j], (size_t)kn * sizeof(T));
        }
    }
}

// RGB/multi-sample variant: de-interleaves a chunky strip (input
// buf[(k*x + j)*samples + c]) into the column-major (y, x, c, z) MATLAB output
// while transposing x/y. Only used when samples>1; the grayscale path keeps
// using flipTransposeStrip above, so its hot loop is unchanged.
template <typename T>
static inline void flipTransposeStripRGB(T* out, const T* buf, int64_t x, int64_t y,
                                         int64_t stripRows, int64_t rowOff, int64_t sliceOff,
                                         int64_t samples) {
    if (sizeof(T) <= 2 && samples == 3) { flipTransposeStripColor<T, 3>(out, buf, x, y, stripRows, rowOff, sliceOff); return; }
    constexpr int64_t TILE = 128;
    const int64_t chanStride = x * y;     // output channel-plane stride
    const int64_t inRow = x * samples;    // input (chunky) row stride, in elements
    for (int64_t c = 0; c < samples; c++) {
        T* outc = out + c * chanStride + sliceOff;
        const T* bufc = buf + c;
        for (int64_t jt = 0; jt < x; jt += TILE) {
            const int64_t jEnd = (jt + TILE < x) ? jt + TILE : x;
            for (int64_t kt = 0; kt < stripRows; kt += TILE) {
                const int64_t kEnd = (kt + TILE < stripRows) ? kt + TILE : stripRows;
                for (int64_t j = jt; j < jEnd; j++) {
                    T* o = outc + (j * y) + rowOff;   // contiguous in k
                    const T* b = bufc + j * samples;  // strided in k (step inRow)
                    for (int64_t k = kt; k < kEnd; k++) o[k] = b[k * inRow];
                }
            }
        }
    }
}

// Number of consecutive strips to decode before each flip transpose. One
// transpose writes a few elements into every output column, so its cost per
// column (a cache line, and a page once columns are 4 KB apart) is paid again
// for every strip. Strips of only a row or two are common: libtiff splits a
// single large uncompressed strip into one-row strips, and many writers use
// ~8 KB strips. Transposing runs of about 16 rows made flip reads of one- and
// two-row strips 2-12x faster (Xeon and Apple M2, 1-48 threads); longer runs
// gained little and were slower with 8-row strips. Strips of 16+ rows are
// transposed one at a time as before. The byte cap bounds the per-thread
// buffer for very wide rows.
static int64_t stripsPerTranspose(uint64_t stripSize, uint64_t rowBytes){
    const uint64_t targetRows = 16;
    const uint64_t maxBytes = (uint64_t)4 << 20;
    const uint64_t rows = std::min<uint64_t>(targetRows, std::max<uint64_t>(1, maxBytes / std::max<uint64_t>(1, rowBytes)));
    return (int64_t)std::max<uint64_t>(1, rows / std::max<uint64_t>(1, stripSize));
}

// Whether the strips of the current directory can be copied straight from the
// file: no compression, normal bit order, and libtiff's strip size equal to
// rows x row bytes (so no subsampling or padding to undo).
static bool rawStripsOK(TIFF* tif, uint64_t stripSize, uint64_t rowBytes){
    uint16_t compression = COMPRESSION_NONE, fillOrder = FILLORDER_MSB2LSB;
    TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &compression);
    TIFFGetFieldDefaulted(tif, TIFFTAG_FILLORDER, &fillOrder);
    return compression == COMPRESSION_NONE && fillOrder == FILLORDER_MSB2LSB && !TIFFIsTiled(tif)
           && (uint64_t)TIFFStripSize(tif) == stripSize*rowBytes;
}

// Bytes per read when a flip read copies uncompressed strips into its buffer.
static const uint64_t rawFlipBlockBytes = (uint64_t)1 << 20;

// Read strips [first, last) of the current directory with one call when they
// are stored back to back with exactly the expected sizes, swapping bytes the
// way libtiff would. libtiff splits a large uncompressed strip into ~8 KB
// strips and reads each one separately; on NFS every read call has a fixed
// cost, which made stacks of small uncompressed slices up to 1.9x slower than
// v1.6.2's memory-mapped reads. base is the first strip of the plane being
// read (0 unless the file is planar). Returns false if the layout does not
// match or the read comes up short, so the caller falls back to libtiff strip
// by strip, which also reports real errors.
static bool readRawStrips(TIFF* tif, int64_t first, int64_t last, int64_t base, uint64_t stripSize, uint64_t y,
                          uint64_t rowBytes, uint64_t bits, uint8_t* dst){
    uint64_t *offsets = NULL, *counts = NULL;
    if(!TIFFGetField(tif, TIFFTAG_STRIPOFFSETS, &offsets) || !TIFFGetField(tif, TIFFTAG_STRIPBYTECOUNTS, &counts)
       || !offsets || !counts || (uint64_t)last > TIFFNumberOfStrips(tif)) return false;
    uint64_t total = 0;
    for(int64_t i = first; i < last; i++){
        const uint64_t rows = std::min<uint64_t>(stripSize, y - (uint64_t)(i - base)*stripSize);
        if(counts[i] != rows*rowBytes || offsets[i] != offsets[first] + total) return false;
        total += counts[i];
    }
    thandle_t h = TIFFClientdata(tif);
    if(TIFFGetSeekProc(tif)(h, (toff_t)offsets[first], SEEK_SET) != (toff_t)offsets[first]) return false;
    if((uint64_t)TIFFGetReadProc(tif)(h, dst, (tmsize_t)total) != total) return false;
    if(TIFFIsByteSwapped(tif)){
        switch(bits){
            case 16: TIFFSwabArrayOfShort(reinterpret_cast<uint16_t*>(dst), (tmsize_t)(total/2)); break;
            case 32: TIFFSwabArrayOfLong(reinterpret_cast<uint32_t*>(dst), (tmsize_t)(total/4)); break;
            case 64: TIFFSwabArrayOfLong8(reinterpret_cast<uint64_t*>(dst), (tmsize_t)(total/8)); break;
        }
    }
    return true;
}

// LZW strips and tiles are decoded by lzwDecode rather than libtiff when the
// directory needs nothing else from libtiff (no predictor, the usual bit order,
// the machine's byte order, no subsampling): about 2x faster on microscope
// data, and the same bytes. Anything else, and any strip lzwDecode cannot
// decode, goes to libtiff, so errors and partial data are exactly libtiff's.
static bool lzwFastPath(TIFF* tif){
    uint16_t compression = COMPRESSION_NONE, predictor = PREDICTOR_NONE, fillOrder = FILLORDER_MSB2LSB, photometric = PHOTOMETRIC_MINISBLACK;
    TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &compression);
    if(compression != COMPRESSION_LZW || TIFFIsByteSwapped(tif)) return false;
    TIFFGetFieldDefaulted(tif, TIFFTAG_PREDICTOR, &predictor);
    TIFFGetFieldDefaulted(tif, TIFFTAG_FILLORDER, &fillOrder);
    TIFFGetField(tif, TIFFTAG_PHOTOMETRIC, &photometric);
    return predictor == PREDICTOR_NONE && fillOrder == FILLORDER_MSB2LSB && photometric != PHOTOMETRIC_YCBCR;
}

// The stored bytes of a strip or tile, read with the handle's own I/O; returns
// how many, or 0. Like readRawStrips, a failure reports nothing: libtiff reads
// it again and does.
static uint64_t readStrile(TIFF* tif, uint32_t strile, std::vector<uint8_t>& raw, uint64_t maxBytes){
    const uint64_t offset = TIFFGetStrileOffset(tif, strile), bytes = TIFFGetStrileByteCount(tif, strile);
    if(!bytes || bytes > maxBytes) return 0;
    if(raw.size() < bytes) raw.resize(bytes);
    thandle_t h = TIFFClientdata(tif);
    const bool ok = TIFFGetSeekProc(tif)(h, (toff_t)offset, SEEK_SET) == (toff_t)offset
                    && (uint64_t)TIFFGetReadProc(tif)(h, raw.data(), (tmsize_t)bytes) == bytes;
    return ok ? bytes : 0;
}

// TIFFReadEncodedStrip, decoding LZW with lzwDecode when it can. raw is the
// caller's buffer for the stored bytes, reused from strip to strip.
static tmsize_t readEncodedStrip(TIFF* tif, uint32_t strip, void* buf, tmsize_t size, std::vector<uint8_t>& raw){
    if(lzwFastPath(tif) && !TIFFIsTiled(tif) && strip < TIFFNumberOfStrips(tif)){
        // The bytes libtiff decodes: the strip's rows (fewer in the last strip
        // of each plane), and at most size
        uint32_t length = 0, rowsPerStrip = 0;
        TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &length);
        TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rowsPerStrip);
        if(rowsPerStrip > length) rowsPerStrip = length;
        if(rowsPerStrip){
            const uint32_t stripsPerPlane = length/rowsPerStrip + (length % rowsPerStrip != 0);
            uint32_t rows = length - (strip % stripsPerPlane)*rowsPerStrip;
            if(rows > rowsPerStrip) rows = rowsPerStrip;
            tmsize_t want = TIFFVStripSize(tif, rows);
            if(size >= 0 && size < want) want = size;
            const uint64_t n = want > 0 ? readStrile(tif, strip, raw, 2*(uint64_t)want + 1024) : 0;
            if(n && lzwDecode(raw.data(), n, static_cast<uint8_t*>(buf), (uint64_t)want)) return want;
        }
    }
    return TIFFReadEncodedStrip(tif, strip, buf, size);
}

// TIFFReadEncodedTile, decoding LZW with lzwDecode when it can.
static tmsize_t readEncodedTile(TIFF* tif, uint32_t tile, void* buf, tmsize_t size, std::vector<uint8_t>& raw){
    if(lzwFastPath(tif) && TIFFIsTiled(tif) && tile < TIFFNumberOfTiles(tif)){
        tmsize_t want = TIFFTileSize(tif);
        if(size >= 0 && size < want) want = size;
        const uint64_t n = want > 0 ? readStrile(tif, tile, raw, 2*(uint64_t)want + 1024) : 0;
        if(n && lzwDecode(raw.data(), n, static_cast<uint8_t*>(buf), (uint64_t)want)) return want;
    }
    return TIFFReadEncodedTile(tif, tile, buf, size);
}

// ---- Tiled TIFF support -------------------------------------------------
// A tile is a sub-rectangle rather than a full-width strip, so its rows are not
// contiguous in the output (the no-flip path cannot decode straight into the
// output like it does for strips) and libtiff pads edge tiles out to a full
// tile. validW/validH bound every copy to the part inside the image.

// Copy one decoded tile into the row-major (no-flip) output, row by row.
tmsize_t decodeStrip(TIFF* tif, uint32_t strip, void* buf, tmsize_t size, std::vector<uint8_t>& raw){
    return readEncodedStrip(tif, strip, buf, size, raw);
}

tmsize_t decodeTile(TIFF* tif, uint32_t tile, void* buf, tmsize_t size, std::vector<uint8_t>& raw){
    return readEncodedTile(tif, tile, buf, size, raw);
}

static inline void copyTileNoFlip(uint8_t* out, const uint8_t* buf, int64_t x,
                                  int64_t tileX0, int64_t tileY0,
                                  int64_t validW, int64_t validH,
                                  int64_t tw, int64_t sliceOff,
                                  int64_t samples, int64_t bytes) {
    const int64_t px = samples * bytes;      // bytes per pixel
    const int64_t inRow = tw * px;           // padded tile row stride
    const int64_t outRow = x * px;           // image row stride
    const int64_t copyBytes = validW * px;
    uint8_t* o = out + sliceOff + ((tileY0 * x) + tileX0) * px;
    const uint8_t* b = buf;
    for (int64_t r = 0; r < validH; r++) {
        memcpy(o, b, (size_t)copyBytes);
        o += outRow;
        b += inRow;
    }
}

// Tile equivalent of flipTransposeStrip: transpose one tile into the
// column-major (y, x, z) MATLAB output. j = output column (input x),
// k = output row within the tile (input y).
template <typename T>
static inline void flipTransposeTile(T* out, const T* buf, int64_t y,
                                     int64_t tileX0, int64_t tileY0,
                                     int64_t validW, int64_t validH,
                                     int64_t tw, int64_t sliceOff) {
    constexpr int64_t TILE = 128;
    for (int64_t jt = 0; jt < validW; jt += TILE) {
        const int64_t jEnd = (jt + TILE < validW) ? jt + TILE : validW;
        for (int64_t kt = 0; kt < validH; kt += TILE) {
            const int64_t kEnd = (kt + TILE < validH) ? kt + TILE : validH;
            for (int64_t j = jt; j < jEnd; j++) {
                T* o = out + ((tileX0 + j) * y) + tileY0 + sliceOff;  // contiguous in k
                const T* b = buf + j;                                 // strided in k (step tw)
                for (int64_t k = kt; k < kEnd; k++) o[k] = b[k * tw];
            }
        }
    }
}

// Tile equivalent of flipTransposeStripRGB (chunky multi-sample tiles).
template <typename T>
static inline void flipTransposeTileRGB(T* out, const T* buf, int64_t x, int64_t y,
                                        int64_t tileX0, int64_t tileY0,
                                        int64_t validW, int64_t validH,
                                        int64_t tw, int64_t sliceOff, int64_t samples) {
    constexpr int64_t TILE = 128;
    const int64_t chanStride = x * y;        // output channel-plane stride
    const int64_t inRow = tw * samples;      // input (chunky) tile row stride
    for (int64_t c = 0; c < samples; c++) {
        T* outc = out + c * chanStride + sliceOff;
        const T* bufc = buf + c;
        for (int64_t jt = 0; jt < validW; jt += TILE) {
            const int64_t jEnd = (jt + TILE < validW) ? jt + TILE : validW;
            for (int64_t kt = 0; kt < validH; kt += TILE) {
                const int64_t kEnd = (kt + TILE < validH) ? kt + TILE : validH;
                for (int64_t j = jt; j < jEnd; j++) {
                    T* o = outc + ((tileX0 + j) * y) + tileY0;
                    const T* b = bufc + j * samples;
                    for (int64_t k = kt; k < kEnd; k++) o[k] = b[k * inRow];
                }
            }
        }
    }
}

// ---- Planar color -------------------------------------------------------
// A planar (PLANARCONFIG=2) file stores each color as its own image: every
// strip or tile of the first color, then of the next, each holding one sample
// per pixel. The output layouts are the same as for chunky files. The flip
// (MATLAB) layout already keeps each color in its own (y, x) plane, so a
// planar strip or tile is transposed into it like a grayscale one. The no-flip
// layout keeps each pixel's colors together, so the planes are interleaved.

// Flip: transpose `rows` decoded rows of color p, starting at image row
// rowOff, into that color's plane of output slice sliceIdx.
static void flipPlanarRows(void* out, const uint8_t* buf, int64_t x, int64_t y, int64_t bits, int64_t samples,
                           int64_t rowOff, int64_t rows, int64_t sliceIdx, int64_t p){
    const int64_t planeOff = (sliceIdx*samples + p)*x*y;
    switch(bits){
        case 8:  flipTransposeStrip<uint8_t>(static_cast<uint8_t*>(out), buf, x, y, rows, rowOff, planeOff); break;
        case 16: flipTransposeStrip<uint16_t>(static_cast<uint16_t*>(out), reinterpret_cast<const uint16_t*>(buf), x, y, rows, rowOff, planeOff); break;
        case 32: flipTransposeStrip<uint32_t>(static_cast<uint32_t*>(out), reinterpret_cast<const uint32_t*>(buf), x, y, rows, rowOff, planeOff); break;
        case 64: flipTransposeStrip<uint64_t>(static_cast<uint64_t*>(out), reinterpret_cast<const uint64_t*>(buf), x, y, rows, rowOff, planeOff); break;
    }
}

// With the number of colors fixed at compile time the compiler writes whole
// pixels at once: RGBA and 16- and 32-bit RGB interleave 1.7-10x faster than
// one color at a time.
template <typename T, int S>
static void interleaveFixed(T* out, const T* buf, uint64_t x, uint64_t rows, uint64_t planeStride){
    for(uint64_t r = 0; r < rows; r++){
        T* o = out + r*x*S;
        const T* b = buf + r*x;
        for(uint64_t j = 0; j < x; j++)
            for(int p = 0; p < S; p++) o[j*S + p] = b[p*planeStride + j];
    }
}

// 8-bit RGB, which the compiler does not vectorize: four pixels at a time as
// three 32-bit words, 2.7x faster than a byte at a time.
static void interleaveRGB8(uint8_t* out, const uint8_t* buf, uint64_t x, uint64_t rows, uint64_t planeStride){
    for(uint64_t r = 0; r < rows; r++){
        uint8_t* o = out + r*x*3;
        const uint8_t *R = buf + r*x, *G = R + planeStride, *B = G + planeStride;
        uint64_t j = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        for(; j + 4 <= x; j += 4){
            uint32_t r4, g4, b4;
            memcpy(&r4, R + j, 4); memcpy(&g4, G + j, 4); memcpy(&b4, B + j, 4);
            const uint32_t w0 = (r4 & 0xFF) | (g4 & 0xFF) << 8 | (b4 & 0xFF) << 16 | (r4 >> 8 & 0xFF) << 24;
            const uint32_t w1 = (g4 >> 8 & 0xFF) | (b4 >> 8 & 0xFF) << 8 | (r4 >> 16 & 0xFF) << 16 | (g4 >> 16 & 0xFF) << 24;
            const uint32_t w2 = (b4 >> 16 & 0xFF) | (r4 >> 24) << 8 | (g4 >> 24) << 16 | (b4 >> 24) << 24;
            memcpy(o + j*3, &w0, 4); memcpy(o + j*3 + 4, &w1, 4); memcpy(o + j*3 + 8, &w2, 4);
        }
#endif
        for(; j < x; j++){ o[j*3] = R[j]; o[j*3 + 1] = G[j]; o[j*3 + 2] = B[j]; }
    }
}

template <typename T>
static void interleavePlanes(T* out, const T* buf, uint64_t x, uint64_t rows, uint64_t samples, uint64_t planeStride){
    if(samples == 3){ interleaveFixed<T, 3>(out, buf, x, rows, planeStride); return; }
    if(samples == 4){ interleaveFixed<T, 4>(out, buf, x, rows, planeStride); return; }
    for(uint64_t r = 0; r < rows; r++){
        T* o = out + r*x*samples;
        for(uint64_t p = 0; p < samples; p++){
            const T* b = buf + p*planeStride + r*x;
            for(uint64_t j = 0; j < x; j++) o[j*samples + p] = b[j];
        }
    }
}

// No-flip: interleave `rows` decoded rows of every color (color p's rows at
// buf + p*planeBytes), starting at image row rowOff, into output slice sliceIdx.
static void interleavePlanarRows(void* out, const uint8_t* buf, uint64_t x, uint64_t y, uint64_t bits, uint64_t samples,
                                 uint64_t rowOff, uint64_t rows, uint64_t sliceIdx, uint64_t planeBytes){
    const uint64_t first = (sliceIdx*y + rowOff)*x*samples;   // in samples
    switch(bits){
        case 8:
            if(samples == 3) interleaveRGB8(static_cast<uint8_t*>(out) + first, buf, x, rows, planeBytes);
            else interleavePlanes<uint8_t>(static_cast<uint8_t*>(out) + first, buf, x, rows, samples, planeBytes);
            break;
        case 16: interleavePlanes<uint16_t>(static_cast<uint16_t*>(out) + first, reinterpret_cast<const uint16_t*>(buf), x, rows, samples, planeBytes/2); break;
        case 32: interleavePlanes<uint32_t>(static_cast<uint32_t*>(out) + first, reinterpret_cast<const uint32_t*>(buf), x, rows, samples, planeBytes/4); break;
        case 64: interleavePlanes<uint64_t>(static_cast<uint64_t*>(out) + first, reinterpret_cast<const uint64_t*>(buf), x, rows, samples, planeBytes/8); break;
    }
}

// Read strips [sBegin, sEnd) of every color of the current directory into
// output slice sliceIdx, `step` strips at a time. buffer holds one block of
// blockBytes (flip), or one per color, blockBytes apart (no-flip). raw reads
// back-to-back uncompressed strips with one call (see readRawStrips). Returns
// the strip that could not be read, or -1.
static int64_t readPlanarStrips(TIFF* tif, uint8_t* buffer, uint64_t blockBytes, void* out,
                                uint64_t x, uint64_t y, uint64_t bits, uint64_t samples, uint64_t stripSize,
                                int64_t sBegin, int64_t sEnd, int64_t step, bool raw, int64_t sliceIdx, uint8_t flipXY,
                                std::vector<uint8_t>& lzwRaw){
    const uint64_t rowBytes = x*(bits/8);
    const int64_t stripsPerPlane = (int64_t)((y + stripSize - 1)/stripSize);
    for(int64_t first = sBegin; first < sEnd; first += step){
        const int64_t last = std::min<int64_t>(first + step, sEnd);
        const int64_t rowOff = first*(int64_t)stripSize;
        const int64_t rows = std::min<int64_t>((last - first)*(int64_t)stripSize, (int64_t)y - rowOff);
        for(uint64_t p = 0; p < samples; p++){
            const int64_t base = (int64_t)p*stripsPerPlane;
            uint8_t* dst = buffer + (flipXY ? 0 : p*blockBytes);
            if(!(raw && readRawStrips(tif, base + first, base + last, base, stripSize, y, rowBytes, bits, dst)))
                for(int64_t i = first; i < last; i++)
                    if(readEncodedStrip(tif, (uint32_t)(base + i), dst + (i - first)*stripSize*rowBytes, stripSize*rowBytes, lzwRaw) < 0)
                        return base + i;
            if(flipXY) flipPlanarRows(out, dst, (int64_t)x, (int64_t)y, (int64_t)bits, (int64_t)samples, rowOff, rows, sliceIdx, (int64_t)p);
        }
        if(!flipXY) interleavePlanarRows(out, buffer, x, y, bits, samples, (uint64_t)rowOff, (uint64_t)rows, (uint64_t)sliceIdx, blockBytes);
    }
    return -1;
}

// Place one decoded tile of color p: transposed into that color's plane
// (flip), or spread over each pixel's samples (no-flip).
template <typename T>
static void placePlanarTileT(T* out, const T* buf, int64_t x, int64_t y, int64_t tileX0, int64_t tileY0,
                             int64_t validW, int64_t validH, int64_t tw, int64_t sliceIdx, int64_t samples,
                             int64_t p, uint8_t flipXY){
    if(flipXY){
        flipTransposeTile<T>(out, buf, y, tileX0, tileY0, validW, validH, tw, (sliceIdx*samples + p)*x*y);
        return;
    }
    for(int64_t r = 0; r < validH; r++){
        T* o = out + ((sliceIdx*y + tileY0 + r)*x + tileX0)*samples + p;
        const T* b = buf + r*tw;
        for(int64_t c = 0; c < validW; c++) o[c*samples] = b[c];
    }
}

static void placePlanarTile(void* out, const uint8_t* buf, int64_t x, int64_t y, int64_t bits, int64_t tileX0, int64_t tileY0,
                            int64_t validW, int64_t validH, int64_t tw, int64_t sliceIdx, int64_t samples, int64_t p, uint8_t flipXY){
    switch(bits){
        case 8:  placePlanarTileT<uint8_t>(static_cast<uint8_t*>(out), buf, x, y, tileX0, tileY0, validW, validH, tw, sliceIdx, samples, p, flipXY); break;
        case 16: placePlanarTileT<uint16_t>(static_cast<uint16_t*>(out), reinterpret_cast<const uint16_t*>(buf), x, y, tileX0, tileY0, validW, validH, tw, sliceIdx, samples, p, flipXY); break;
        case 32: placePlanarTileT<uint32_t>(static_cast<uint32_t*>(out), reinterpret_cast<const uint32_t*>(buf), x, y, tileX0, tileY0, validW, validH, tw, sliceIdx, samples, p, flipXY); break;
        case 64: placePlanarTileT<uint64_t>(static_cast<uint64_t*>(out), reinterpret_cast<const uint64_t*>(buf), x, y, tileX0, tileY0, validW, validH, tw, sliceIdx, samples, p, flipXY); break;
    }
}

// Decode tiles [tileStart, tileEnd) of the current directory into the output.
// Shared by the 2D and 3D readers (they differ only in how tiles are split
// across workers). For a planar file, tile t of every color is read. Returns 1
// and sets failedTile if a tile cannot be read.
static uint8_t readTilesInto(TIFF* tif, uint8_t* buffer, int64_t tileBufBytes,
                             void* out, int64_t x, int64_t y, int64_t bits,
                             int64_t samples, bool planar, int64_t tw, int64_t tl,
                             int64_t tilesAcross, int64_t tileStart, int64_t tileEnd,
                             int64_t sliceIdx, uint8_t flipXY, int64_t* failedTile,
                             std::vector<uint8_t>& lzwRaw) {
    const int64_t bytes = bits / 8;
    const int64_t tilesPerPlane = tilesAcross * ((y + tl - 1) / tl);
    for (int64_t t = tileStart; t < tileEnd; t++) {
        const int64_t tileY0 = (t / tilesAcross) * tl;
        const int64_t tileX0 = (t % tilesAcross) * tw;
        int64_t validH = y - tileY0; if (validH > tl) validH = tl;
        int64_t validW = x - tileX0; if (validW > tw) validW = tw;
        if (validW <= 0 || validH <= 0) continue;

        if (planar) {
            for (int64_t p = 0; p < samples; p++) {
                const int64_t tile = p * tilesPerPlane + t;
                if (readEncodedTile(tif, (uint32_t)tile, buffer, tileBufBytes, lzwRaw) < 0) {
                    *failedTile = tile;
                    return 1;
                }
                placePlanarTile(out, buffer, x, y, bits, tileX0, tileY0, validW, validH, tw, sliceIdx, samples, p, flipXY);
            }
            continue;
        }

        if (readEncodedTile(tif, (uint32_t)t, buffer, tileBufBytes, lzwRaw) < 0) {
            *failedTile = t;
            return 1;
        }
        if (!flipXY) {
            copyTileNoFlip((uint8_t*)out, buffer, x, tileX0, tileY0, validW, validH, tw,
                           sliceIdx * y * x * samples * bytes, samples, bytes);
            continue;
        }
        if (samples == 1) {
            const int64_t sliceOff = sliceIdx * x * y;
            switch (bits) {
                case 8:
                    flipTransposeTile<uint8_t>((uint8_t*)out, (const uint8_t*)buffer, y, tileX0, tileY0, validW, validH, tw, sliceOff);
                    break;
                case 16:
                    flipTransposeTile<uint16_t>((uint16_t*)out, (const uint16_t*)buffer, y, tileX0, tileY0, validW, validH, tw, sliceOff);
                    break;
                case 32:
                    flipTransposeTile<float>((float*)out, (const float*)buffer, y, tileX0, tileY0, validW, validH, tw, sliceOff);
                    break;
                case 64:
                    flipTransposeTile<double>((double*)out, (const double*)buffer, y, tileX0, tileY0, validW, validH, tw, sliceOff);
                    break;
            }
        }
        else {
            const int64_t sliceOff = sliceIdx * x * y * samples;
            switch (bits) {
                case 8:
                    flipTransposeTileRGB<uint8_t>((uint8_t*)out, (const uint8_t*)buffer, x, y, tileX0, tileY0, validW, validH, tw, sliceOff, samples);
                    break;
                case 16:
                    flipTransposeTileRGB<uint16_t>((uint16_t*)out, (const uint16_t*)buffer, x, y, tileX0, tileY0, validW, validH, tw, sliceOff, samples);
                    break;
                case 32:
                    flipTransposeTileRGB<float>((float*)out, (const float*)buffer, x, y, tileX0, tileY0, validW, validH, tw, sliceOff, samples);
                    break;
                case 64:
                    flipTransposeTileRGB<double>((double*)out, (const double*)buffer, x, y, tileX0, tileY0, validW, validH, tw, sliceOff, samples);
                    break;
            }
        }
    }
    return 0;
}

// Open the file for one reader thread. On Linux this skips libtiff's memory
// map. With every thread mapping the whole file, a read ended with each thread
// unmapping it; the kernel serializes those unmaps and they stall the other
// threads' page faults, which cost up to ~0.4 s at the end of a 2 s read.
// Reading through read() only adds a copy of the compressed strips. On macOS
// stacks of many small strips took longer that way (see openToRead) and Windows
// is unmeasured, so they keep the mapping.
static TIFF* openReaderTiff(const char* fileName){
    return tiffOpenPath(fileName, openToRead);
}

// Place one decoded scanline (row `row` of output slice `slice`) in the output.
// No-flip keeps the chunky row-major (z, y, x, c) layout the strip path writes;
// flip writes the column-major MATLAB (y, x, c, z) layout, matching
// flipTransposeStrip and flipTransposeStripRGB. Bit-exact copies, so the
// sample format does not matter.
template <typename T>
static void placeScanlineFlipped(T* out, const T* line, uint64_t x, uint64_t y,
                                 uint64_t samples, uint64_t row, uint64_t slice){
    T* base = out + slice*x*y*samples + row;
    for(uint64_t j = 0; j < x; j++)
        for(uint64_t c = 0; c < samples; c++)
            base[j*y + c*x*y] = line[j*samples + c];
}

static void placeScanline(void* out, const void* line, uint64_t x, uint64_t y, uint64_t samples,
                          uint64_t bits, uint64_t row, uint64_t slice, uint8_t flipXY){
    const uint64_t rowBytes = x*samples*(bits/8);
    if(!flipXY){
        memcpy(static_cast<uint8_t*>(out) + (slice*y + row)*rowBytes, line, rowBytes);
        return;
    }
    switch(bits){
        case 8:  placeScanlineFlipped(static_cast<uint8_t*>(out),  static_cast<const uint8_t*>(line),  x, y, samples, row, slice); break;
        case 16: placeScanlineFlipped(static_cast<uint16_t*>(out), static_cast<const uint16_t*>(line), x, y, samples, row, slice); break;
        case 32: placeScanlineFlipped(static_cast<uint32_t*>(out), static_cast<const uint32_t*>(line), x, y, samples, row, slice); break;
        case 64: placeScanlineFlipped(static_cast<uint64_t*>(out), static_cast<const uint64_t*>(line), x, y, samples, row, slice); break;
    }
}

// Place one decoded scanline of color p of a planar file (one sample per pixel).
template <typename T>
static void placePlanarScanlineT(T* out, const T* line, uint64_t x, uint64_t y, uint64_t samples, uint64_t p,
                                 uint64_t row, uint64_t slice, uint8_t flipXY){
    if(flipXY){
        T* base = out + (slice*samples + p)*x*y + row;
        for(uint64_t j = 0; j < x; j++) base[j*y] = line[j];
        return;
    }
    T* base = out + (slice*y + row)*x*samples + p;
    for(uint64_t j = 0; j < x; j++) base[j*samples] = line[j];
}

static void placePlanarScanline(void* out, const void* line, uint64_t x, uint64_t y, uint64_t samples, uint64_t p,
                                uint64_t bits, uint64_t row, uint64_t slice, uint8_t flipXY){
    switch(bits){
        case 8:  placePlanarScanlineT(static_cast<uint8_t*>(out),  static_cast<const uint8_t*>(line),  x, y, samples, p, row, slice, flipXY); break;
        case 16: placePlanarScanlineT(static_cast<uint16_t*>(out), static_cast<const uint16_t*>(line), x, y, samples, p, row, slice, flipXY); break;
        case 32: placePlanarScanlineT(static_cast<uint32_t*>(out), static_cast<const uint32_t*>(line), x, y, samples, p, row, slice, flipXY); break;
        case 64: placePlanarScanlineT(static_cast<uint64_t*>(out), static_cast<const uint64_t*>(line), x, y, samples, p, row, slice, flipXY); break;
    }
}

// Colors stored as separate planes, each read on its own (1 if chunky).
static uint16_t planesOf(TIFF* tif){
    uint16_t spp = 1, planarConfig = PLANARCONFIG_CONTIG;
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planarConfig);
    return (spp > 1 && planarConfig == PLANARCONFIG_SEPARATE) ? spp : 1;
}

// Puts directory dir's start, when the caller knows it (TiffInfo::offsets), in
// the handle's directory map, so that TIFFSetDirectory reads that directory
// straight away instead of walking the directories before it (see tiffdirs.h):
// a thread of a stack's read, or every thread of a slice's, walked up to every
// directory before its own, a read each (a millisecond each, cold, on VAST).
static inline void knowDirectory(TIFF* tif, uint64_t dir, const std::vector<uint64_t>* offsets){
    if(tif && offsets && dir < offsets->size()) _TIFFCheckDirNumberAndOffset(tif, (tdir_t)dir, (*offsets)[dir]);
}

// Where directory dir (> 0) of the file starts, for a call that does not know it, found by one walk along the links with
// pread(), whose place every handle is then given: without a memory map libtiff takes two reads and two seeks for each
// directory, and every handle walked for itself. A read takes one directory, of the last one's size, or 64 KiB once
// several directories in a row lie close together. Where they lie further apart, but less than 128 KiB, the file system is
// asked for up to 1 MiB of the way ahead of the reads, each of which would else be a trip to the file server of its own (the
// map fetched the neighborhood of each directory: without either, a first read took up to 15 times as long as with the map).
// 0: not found, for whatever reason (a link past the end of the file, back to a directory walked already, or to none):
// libtiff then walks itself, with its own errors. Not where handles have the map.
static uint64_t findDirectory(TIFF* tif, const uint64_t dir){
#ifdef CPPTIFF_READS_WITHOUT_MAP
    if(dir >= 1048576) return 0;   // (libtiff reads no directory from there on)
    const int fd = TIFFFileno(tif);
    const bool big = TIFFIsBigTIFF(tif), swab = TIFFIsByteSwapped(tif);
    const uint64_t head = big ? 8 : 2, entry = big ? 20 : 12, link = big ? 8 : 4, most = 65536;
    // (a call of posix_fadvise fetches no more than the file system reads ahead at once, 128 KiB by default: 4 MiB asked for with
    // one call took first reads up to 8 times as long as with the map again)
    const uint64_t window = 1 << 20, piece = 1 << 17, far = 1 << 17;
    std::unique_ptr<uint8_t[]> block(new (std::nothrow) uint8_t[most + 8 + 65535*20 + 8]);
    if(!block) return 0;
    uint64_t from = 0, held = 0, size = 512, near = 0;   // (block: held bytes of the file at from; size: the last directory's)
    // (n bytes of the file at at, read with as many after them as a read takes; nullptr if they are not there)
    auto bytes = [&](const uint64_t at, const uint64_t n) -> const uint8_t* {
        if(at > (uint64_t)INT64_MAX - (n + most)) return nullptr;
        if(at < from || at + n > from + held){
            const ssize_t got = pread(fd, block.get(), std::max(n, near >= 4 ? most : std::min(size, most)), (off_t)at);
            from = at;
            held = got > 0 ? (uint64_t)got : 0;
            if(held < n) return nullptr;
        }
        return block.get() + (at - from);
    };
    auto number = [&](const uint8_t* b, const uint64_t n){
        uint64_t v = 0;
        for(uint64_t i = 0; i < n; i++) v |= (uint64_t)b[swab ? n - 1 - i : i] << 8*i;
        return v;
    };
    uint64_t apart = far, asked = 0, askedEnd = 0;   // (how far the last link led; the bytes of the file asked for)
    bool up = true;                                  // (and which way)
    auto askAhead = [&](const uint64_t at, const uint64_t left){
        const uint64_t way = std::min(window, left*apart), end = at + size;
        // (the way up begins one link back: directories swapped in pairs lead back again and again, and are not to begin anew each time)
        if(at < asked || at > askedEnd){ asked = up ? at - std::min(at, apart) : end; askedEnd = up ? at : end; }
        const uint64_t ahead = up ? askedEnd - at : at - std::min(at, asked);
        if(ahead >= std::min(window/2, left*apart)) return;
        if(up) for(const uint64_t to = at + way + size; askedEnd < to; askedEnd += piece) posix_fadvise(fd, (off_t)askedEnd, (off_t)piece, POSIX_FADV_WILLNEED);
        else for(const uint64_t to = at - std::min(at, way); asked > to;){
            const uint64_t from = asked - std::min(asked, piece);
            posix_fadvise(fd, (off_t)from, (off_t)(asked - from), POSIX_FADV_WILLNEED);
            asked = from;
        }
    };
    std::vector<uint64_t> walked{TIFFCurrentDirOffset(tif)};
    bool ascending = true;
    uint64_t back = 0, mark = 0;   // (links that lead back so far; where the 1st, 2nd, 4th, 8th, ... of them led: links that go round come to it again)
    for(uint64_t d = 0; d < dir; d++){
        const uint64_t at = walked.back();
        if(near < 4 && apart < far) askAhead(at, dir - d);
        const uint8_t* b = bytes(at, head);
        const uint64_t entries = b ? number(b, head) : 65536;
        if(entries > 65535) return 0;
        size = head + entries*entry + link;
        if(!(b = bytes(at, size))) return 0;
        const uint64_t next = number(b + size - link, link);
        if(!next) return 0;
        up = next > at;
        apart = up ? next - at : at - next;
        if(next > at) near = next - at <= 4096 ? near + 1 : 0;
        else{
            near = 0;
            ascending = false;
            if(next == mark) return 0;
            if(!(back & (back + 1))) mark = next;
            back++;
        }
        walked.push_back(next);
    }
    const uint64_t found = walked.back();
    if(!ascending){
        std::sort(walked.begin(), walked.end());
        if(std::adjacent_find(walked.begin(), walked.end()) != walked.end()) return 0;
    }
    return found;
#else
    (void)tif; (void)dir;
    return 0;
#endif
}

static bool setDirectoryWithRetry(TIFF* tif, uint64_t dir, const std::vector<uint64_t>* offsets = nullptr){
    if(dir > UINT32_MAX) return false;   // (libtiff would take the number's lower 32 bits)
    knowDirectory(tif, dir, offsets);
    for(int attempt = 0; attempt < 3; attempt++)
        if(TIFFSetDirectory(tif, (tdir_t)dir)) return true;
    return false;
}

// ---- Directories unlike the first -----------------------------------------
// A reader plans a read from the first directory: the output's size and its
// pixels (width, height, bits and samples per pixel), and how the directories
// are laid out, which sizes its buffers and the strips or tiles it hands out
// (strips of so many rows, or tiles of a size; chunky or planar). A directory
// laid out otherwise was read with the first's layout, which returned wrong
// data without an error (more rows per strip in the first, planar after
// chunky) or failed (tiles after strips); one of another size or pixel was
// read as garbage, or overflowed the scanline fallback's buffer. Now each
// directory read is compared with the plan: one of another layout is read by
// its own (readOwnLayout), and one that does not fit the output fails the read.
struct DirPlan {
    uint64_t x, y, bits, samples, rowsPerStrip;   // (rowsPerStrip limited to the height)
    uint32_t tileWidth, tileLength;
    bool tiled, planar;
    uint16_t format;   // the first directory's SampleFormat
};

// The samples per pixel that the output of a read has, from which every size and place in it is reckoned: those it was sized
// for, where the caller says so (getTiffInfo's), and otherwise what the first handle of the read finds in the first
// directory (known: 0 until then). Not each handle's own: the file may be another by the time it opens it, and one of more
// samples wrote past the output's end. (Their type likewise: a read's wantFormat, 0 where the caller does not say, see otherType.)
static uint64_t samplesOfOutput(TIFF* tif, std::atomic<uint64_t> &known){
    uint64_t samples = known;
    if(samples) return samples;
    uint16_t spp = 1;
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    return known.compare_exchange_strong(samples, spp) ? spp : samples;
}

// The SampleFormat of a handle's directory (asked of the first, before the handle is moved to another)
static uint16_t formatOf(TIFF* tif){
    uint16_t format = SAMPLEFORMAT_UINT;
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &format);
    return format;
}

// The output's types: signed, float from 16 bits up, and unsigned for the rest
static int typeOf(const uint16_t format, const uint16_t bits){
    return format == SAMPLEFORMAT_INT ? 1 : format == SAMPLEFORMAT_IEEEFP && bits > 8 ? 2 : 0;
}

// Whether a handle just opened, on its first directory, has samples of another type than the read is for (want: a SampleFormat,
// 0 for any), and why (into s): then another file has taken the name since. Between the pages of one file, compareDirectory
// takes one without the tag as of the first's type; without the tag here, the samples are unsigned
static bool otherType(TIFF* tif, const uint16_t want, char* s, const size_t n){
    uint16_t bits = 8;
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bits);
    const uint16_t own = formatOf(tif);
    if(!want || typeOf(own, bits) == typeOf(want, bits)) return false;
    snprintf(s, n, "The file has samples of another type (SampleFormat %u) than when its size was read (%u)\n", (unsigned)own, (unsigned)want);
    return true;
}

bool imageJStored(TIFF* tif, const char* fileName){
    uint32_t w = 0, rps = 0;
    uint16_t b = 1, spp = 1, fillOrder = FILLORDER_MSB2LSB;
    uint64_t* offsets = nullptr;
    TIFFGetFieldDefaulted(tif, TIFFTAG_FILLORDER, &fillOrder);
    if(fillOrder != FILLORDER_MSB2LSB || !TIFFGetField(tif, TIFFTAG_STRIPOFFSETS, &offsets) || !offsets || !offsets[0]) return false;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &b);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rps);
    const uint64_t stripBytes = (uint64_t)w*spp*(b/8)*rps;
    const uint32_t strips = TIFFNumberOfStrips(tif);
    uint32_t s = 1;
    // (by where they start, not by their byte counts, which this reader never needed right)
    while(s < strips && offsets[s] == offsets[0] + s*stripBytes) s++;
    if(s >= strips) return true;
    // (libtiff cuts one big strip into many, those past its byte count at offset 0: one strip whose count is too small
    // is read right all the same. "c": not cut)
    TiffPtr whole(tiffOpenPath(fileName, "rmc"));
    return whole && TIFFNumberOfStrips(whole.get()) == 1;
}

// Whether strips or tiles of the current directory have no place in the file (offset 0, as programs that write sparse
// files leave them): libtiff read uncompressed ones of a file that is not memory-mapped from the file's start, header
// and all, without an error
static bool neverWritten(TIFF* tif){
    uint64_t* offsets = nullptr;
    const bool tiled = TIFFIsTiled(tif) != 0;
    if(!TIFFGetField(tif, tiled ? TIFFTAG_TILEOFFSETS : TIFFTAG_STRIPOFFSETS, &offsets) || !offsets) return false;
    const uint32_t n = tiled ? TIFFNumberOfTiles(tif) : TIFFNumberOfStrips(tif);
    return std::find(offsets, offsets + n, (uint64_t)0) != offsets + n;
}

// Whether tiles of the current directory, compressed with PixarLog, lose samples of the image: libtiff decodes a tile
// by rows of the image's width, and leaves what is over at its end unwritten
static bool pixarLogLoses(TIFF* tif){
    uint32_t w = 0, h = 0, tw = 0, tl = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
    TIFFGetField(tif, TIFFTAG_TILELENGTH, &tl);
    if(!w || !tw || !tl) return true;
    const uint64_t lost = (uint64_t)tw*tl % w;
    // (none of the image where they are all in the padding below it, or, with one column of tiles, right of it)
    return lost && !(h + (lost + tw - 1)/tw <= tl) && !(w + lost <= tw);
}

const char* unreadable(TIFF* tif, uint16_t format, const char* imageJ){
    uint16_t own = format, photometric = PHOTOMETRIC_MINISBLACK;
    if(!TIFFGetField(tif, TIFFTAG_SAMPLEFORMAT, &own) || own == SAMPLEFORMAT_VOID) own = format;
    if(own == SAMPLEFORMAT_COMPLEXINT || own == SAMPLEFORMAT_COMPLEXIEEEFP) return "complex samples (SampleFormat 5 or 6)";
    if(own != format){
        uint16_t bits = 8;
        TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bits);
        if(typeOf(own, bits) != typeOf(format, bits)) return "samples of another type (SampleFormat) than the first directory's";
    }
    // (stored in fewer bytes a row than their samples, so that the rest of the output was never written. Without the tag
    // the subsampling is 2 x 2. Separate planes are all of the image's size to libtiff.)
    TIFFGetField(tif, TIFFTAG_PHOTOMETRIC, &photometric);
    if(photometric == PHOTOMETRIC_YCBCR && planesOf(tif) == 1){
        uint16_t h = 2, v = 2;
        TIFFGetFieldDefaulted(tif, TIFFTAG_YCBCRSUBSAMPLING, &h, &v);
        if(h != 1 || v != 1) return "YCbCr colors with subsampled chroma (YCbCrSubSampling, 2 x 2 without that tag)";
    }
    // (only the first plane was read)
    const bool tiled = TIFFIsTiled(tif) != 0;
    uint32_t depth = 1;
    if(TIFFGetField(tif, TIFFTAG_IMAGEDEPTH, &depth) && depth > 1) return "a volume (ImageDepth above 1)";
    if(tiled){
        uint16_t compression = COMPRESSION_NONE;
        if(TIFFGetField(tif, TIFFTAG_TILEDEPTH, &depth) && depth > 1) return "a volume (TileDepth above 1)";
        TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &compression);
        if(compression == COMPRESSION_PIXARLOG && pixarLogLoses(tif)) return "PixarLog tiles of a size that libtiff does not decode whole";
    }
    if(imageJ) return imageJStored(tif, imageJ) ? nullptr : "an ImageJ stack whose strips are not back to back, or whose bits are in reverse order (FillOrder 2)";
    return neverWritten(tif) ? "strips or tiles that were never written (offset 0)" : nullptr;
}

enum class DirFit { same, otherLayout, none };

// How the current directory compares with the plan. Its tags are in memory
// once the directory is read, so this costs a few lookups a slice.
static DirFit compareDirectory(TIFF* tif, const DirPlan& p){
    uint32_t w = 0, h = 0;
    uint16_t b = 1, spp = 1;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &b);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    if(w != p.x || h != p.y || b != p.bits || spp != p.samples || unreadable(tif, p.format)) return DirFit::none;
    const bool tiled = TIFFIsTiled(tif) != 0;
    if(tiled != p.tiled || (planesOf(tif) > 1) != p.planar) return DirFit::otherLayout;
    if(tiled){
        uint32_t tw = 0, tl = 0;
        TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
        TIFFGetField(tif, TIFFTAG_TILELENGTH, &tl);
        return (tw == p.tileWidth && tl == p.tileLength) ? DirFit::same : DirFit::otherLayout;
    }
    uint32_t rps = 0;
    TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rps);
    return std::max<uint64_t>(1, std::min<uint64_t>(rps, p.y)) == p.rowsPerStrip ? DirFit::same : DirFit::otherLayout;
}

// Why the current directory, number dir, does not fit the read (into s)
static void describeMisfit(char* s, size_t n, TIFF* tif, uint64_t dir, const DirPlan& p){
    uint32_t w = 0, h = 0;
    uint16_t b = 1, spp = 1;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &b);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    if(const char* what = w == p.x && h == p.y && b == p.bits && spp == p.samples ? unreadable(tif, p.format) : nullptr){
        snprintf(s, n, "Directory %llu holds %s, which cpp-tiff does not read\n", (unsigned long long)dir, what);
        return;
    }
    snprintf(s, n, "Directory %llu is %u x %u with %u-bit samples, %u per pixel, where the first is %llu x %llu with %llu-bit samples, %llu per pixel: they cannot be read as one stack\n",
             (unsigned long long)dir, (unsigned)w, (unsigned)h, (unsigned)b, (unsigned)spp, (unsigned long long)p.x,
             (unsigned long long)p.y, (unsigned long long)p.bits, (unsigned long long)p.samples);
}

// Transposes `rows` decoded chunky rows (from image row rowOff) into one slice
// of the flip (column-major) layout, as the strip readers do.
static void flipRows(uint8_t* slice, const uint8_t* buf, uint64_t x, uint64_t y, uint64_t bits, uint64_t samples,
                     uint64_t rowOff, uint64_t rows){
    const int64_t X = (int64_t)x, Y = (int64_t)y, R = (int64_t)rows, O = (int64_t)rowOff, S = (int64_t)samples;
    if(samples == 1){
        switch(bits){
            case 8:  flipTransposeStrip<uint8_t>(slice, buf, X, Y, R, O, 0); break;
            case 16: flipTransposeStrip<uint16_t>(reinterpret_cast<uint16_t*>(slice), reinterpret_cast<const uint16_t*>(buf), X, Y, R, O, 0); break;
            case 32: flipTransposeStrip<float>(reinterpret_cast<float*>(slice), reinterpret_cast<const float*>(buf), X, Y, R, O, 0); break;
            case 64: flipTransposeStrip<double>(reinterpret_cast<double*>(slice), reinterpret_cast<const double*>(buf), X, Y, R, O, 0); break;
        }
        return;
    }
    switch(bits){
        case 8:  flipTransposeStripRGB<uint8_t>(slice, buf, X, Y, R, O, 0, S); break;
        case 16: flipTransposeStripRGB<uint16_t>(reinterpret_cast<uint16_t*>(slice), reinterpret_cast<const uint16_t*>(buf), X, Y, R, O, 0, S); break;
        case 32: flipTransposeStripRGB<float>(reinterpret_cast<float*>(slice), reinterpret_cast<const float*>(buf), X, Y, R, O, 0, S); break;
        case 64: flipTransposeStripRGB<double>(reinterpret_cast<double*>(slice), reinterpret_cast<const double*>(buf), X, Y, R, O, 0, S); break;
    }
}

// Reads the current directory into slice by its own layout: its strips, of
// whatever rows, one at a time, or its tiles, whatever their size, chunky or
// planar. The directory must fit the read (compareDirectory). Returns the
// strip or tile that cannot be read, or -1.
static int64_t readOwnLayout(TIFF* tif, uint8_t* slice, uint64_t x, uint64_t y, uint64_t bits, uint64_t samples,
                             uint8_t flipXY, std::vector<uint8_t>& lzwRaw){
    const bool planar = planesOf(tif) > 1;
    if(TIFFIsTiled(tif)){
        uint32_t tw = 0, tl = 0;
        TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
        TIFFGetField(tif, TIFFTAG_TILELENGTH, &tl);
        const tmsize_t tileBytes = TIFFTileSize(tif);
        if(!tw || !tl || tileBytes <= 0) return 0;
        std::unique_ptr<uint8_t[]> buffer(new uint8_t[(size_t)tileBytes]);
        const int64_t across = (int64_t)((x + tw - 1)/tw), down = (int64_t)((y + tl - 1)/tl);
        int64_t failed = -1;
        readTilesInto(tif, buffer.get(), (int64_t)tileBytes, slice, (int64_t)x, (int64_t)y, (int64_t)bits, (int64_t)samples, planar,
                      (int64_t)tw, (int64_t)tl, across, 0, across*down, 0, flipXY, &failed, lzwRaw);
        return failed;
    }
    uint32_t rps = 0;
    TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rps);
    const uint64_t rows = std::max<uint64_t>(1, std::min<uint64_t>(rps, y)), planes = planar ? samples : 1;
    const uint64_t rowBytes = (planar ? x : x*samples)*(bits/8), perPlane = (y + rows - 1)/rows;
    std::unique_ptr<uint8_t[]> buffer(new uint8_t[rows*rowBytes]);
    for(uint64_t p = 0; p < planes; p++)
        for(uint64_t s = 0; s < perPlane; s++){
            const uint64_t r0 = s*rows, n = std::min<uint64_t>(rows, y - r0);
            const uint32_t strip = (uint32_t)(p*perPlane + s);
            // (a chunky strip read row-major goes straight into place)
            uint8_t* dst = (!flipXY && !planar) ? slice + r0*rowBytes : buffer.get();
            if(readEncodedStrip(tif, strip, dst, (tmsize_t)(n*rowBytes), lzwRaw) < 0) return strip;
            if(dst != buffer.get()) continue;
            if(!planar) flipRows(slice, buffer.get(), x, y, bits, samples, r0, n);
            else if(flipXY) flipPlanarRows(slice, buffer.get(), (int64_t)x, (int64_t)y, (int64_t)bits, (int64_t)samples, (int64_t)r0, (int64_t)n, 0, (int64_t)p);
            else for(uint64_t r = 0; r < n; r++) placePlanarScanline(slice, buffer.get() + r*rowBytes, x, y, samples, p, bits, r0 + r, 0, flipXY);
        }
    return -1;
}

// Backup method in case there are errors reading strips: re-read every slice a
// scanline at a time, each worker taking a block of whole slices. Reports an
// error if a row still cannot be read rather than leaving it unwritten.
static uint8_t readTiffParallelBakAt(uint64_t x, uint64_t y, uint64_t z, const char* fileName, const SliceOut& out, uint64_t bits, uint64_t startSlice, uint8_t flipXY,
                                     const std::vector<uint64_t>* offsets, const uint64_t wantSamples, const uint16_t wantFormat = 0){
    int32_t numWorkers = omp_get_max_threads();
    int32_t batchSize = (z-1)/numWorkers+1;
    uint64_t bytes = bits/8;

    int32_t w;
    std::atomic<uint8_t> err{0};
    std::atomic<uint64_t> outSamples{wantSamples};
    char errString[10000];
    #pragma omp parallel for
    for(w = 0; w < numWorkers; w++){
        if(err) continue;
        const int64_t first = (int64_t)startSlice + (int64_t)w*batchSize;
        const int64_t last = std::min<int64_t>(first + batchSize, (int64_t)(startSlice + z));
        if(first >= last) continue;

        TiffPtr tif(openReaderTiff(fileName));
        if(!tif){
            #pragma omp critical
            {
                err = 1;
                sprintf(errString,"Thread %d: File \"%s\" cannot be opened\n",w,fileName);
            }
            continue;
        }
        char why[160];
        if(otherType(tif.get(), wantFormat, why, sizeof why)){
            #pragma omp critical
            {
                err = 1;
                strcpy(errString, why);
            }
            continue;
        }
        const uint64_t spp = samplesOfOutput(tif.get(), outSamples);
        std::unique_ptr<uint8_t[]> line(new uint8_t[x*spp*bytes]);
        const uint64_t sliceBytes = x*y*spp*bytes;
        // (the first directory's size and pixels; scanlines suit any rows per strip)
        const DirPlan plan{x, y, bits, spp, 1, 0, 0, false, false, formatOf(tif.get())};
        std::vector<uint8_t> lzwRaw;
        for(int64_t dir = first; dir < last && !err; dir++){
            uint8_t* const slice = out.at((uint64_t)(dir - (int64_t)startSlice), sliceBytes);
            if(!setDirectoryWithRetry(tif.get(), (uint64_t)dir, offsets)){
                #pragma omp critical
                {
                    err = 1;
                    sprintf(errString,"Thread %d: Directory %ld cannot be read\n",w,(long)dir);
                }
                break;
            }
            // A directory that does not fit fails the read (its scanlines would
            // overflow the line, or the slice); tiles have no scanlines.
            if(compareDirectory(tif.get(), plan) == DirFit::none){
                #pragma omp critical
                {
                    err = 1;
                    describeMisfit(errString, sizeof errString, tif.get(), (uint64_t)dir, plan);
                }
                break;
            }
            if(TIFFIsTiled(tif.get())){
                const int64_t failed = readOwnLayout(tif.get(), slice, x, y, bits, spp, flipXY, lzwRaw);
                if(failed >= 0){
                    #pragma omp critical
                    {
                        err = 1;
                        sprintf(errString,"Thread %d: Tile %ld of directory %ld cannot be read\n",w,(long)failed,(long)dir);
                    }
                }
                continue;
            }
            const uint16_t planes = planesOf(tif.get());
            for(uint16_t p = 0; p < planes && !err; p++)
            for(uint64_t i = 0; i < y; i++){
                if(TIFFReadScanline(tif.get(), line.get(), (uint32_t)i, p) < 0){
                    #pragma omp critical
                    {
                        err = 1;
                        sprintf(errString,"Thread %d: Row %lu of directory %ld cannot be read\n",w,(unsigned long)i,(long)dir);
                    }
                    break;
                }
                if(planes > 1) placePlanarScanline(slice, line.get(), x, y, spp, p, bits, i, 0, flipXY);
                else placeScanline(slice, line.get(), x, y, spp, bits, i, 0, flipXY);
            }
        }
    }
    if(err){
        printf("%s", errString);
    }
    return err;
}

CPPTIFF_API uint8_t readTiffParallelBak(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint8_t flipXY){
    // (in a child made by fork(), on the thread that forked: see forksafety.h)
    if(cpptiff_fork::needRegionThread()){
        uint8_t r = 1;
        cpptiff_fork::onRegionThread([&]{ r = readTiffParallelBakAt(x, y, z, fileName, SliceOut{tiff, nullptr}, bits, startSlice, flipXY, nullptr, 0); });
        return r;
    }
    return readTiffParallelBakAt(x, y, z, fileName, SliceOut{tiff, nullptr}, bits, startSlice, flipXY, nullptr, 0);
}

// readTiffParallel, given where the directories start when the caller knows (TiffInfo::offsets)
static uint8_t readTiffParallelAt(uint64_t x, uint64_t y, uint64_t z, const char* fileName, const SliceOut& out, uint64_t bits, uint64_t startSlice, uint64_t stripSize, uint8_t flipXY, uint16_t compression,
                                  const std::vector<uint64_t>* offsets, const uint64_t wantSamples, const uint16_t wantFormat = 0){
    uint64_t bytes = bits/8;
    // More rows per strip than the image has (2^32 - 1, the TIFF default, is
    // common) is one strip. The buffers below were sized from it, so a flip
    // read of such a compressed image asked for terabytes and crashed.
    stripSize = std::max<uint64_t>(1, std::min(stripSize, y));
    // Pieces per slice. Each slice was read by one thread, so a stack of a few
    // more slices than threads left most of them idle at the end: on 48
    // threads, 49 slices of 2048 x 2048 LZW took 1.7x as long per slice as 48,
    // and 24 slices left half the threads idle. Such compressed stacks have
    // their slices cut into pieces of whole strips (or tiles), handed out like
    // slices: 49 slices then read 1.4-1.5x faster and 24 slices 1.3-1.6x.
    // A piece costs its thread a directory read, and in the flip layout the
    // pieces of a slice all write to its pages: 24 slices on 24 threads, cut
    // up for no gain in balance, read 10% slower. So slices are only cut when
    // that is predicted to read the stack at least 1.2x faster. Uncompressed
    // stacks keep their schedule below.
    const uint64_t threads = (uint64_t)std::max(1, omp_get_max_threads());
    const uint64_t kPiecesPerThread = 8, kMinSliceBytes = (uint64_t)1 << 20;
    uint64_t parts = 1;
    if(z > 1 && z < kPiecesPerThread*threads && x*y*bytes >= kMinSliceBytes && compression != COMPRESSION_NONE){
        uint64_t units = (y + stripSize - 1)/stripSize;
        bool tiledFile = false;
        // Callers that have the file open pass its compression; otherwise, and
        // for tiles, look at the first directory.
        TiffPtr probe;
        if(!compression || units == 1){
            probe.reset(openReaderTiff(fileName));
            if(probe){
                TIFFGetFieldDefaulted(probe.get(), TIFFTAG_COMPRESSION, &compression);
                tiledFile = TIFFIsTiled(probe.get());
            }
        }
        if(tiledFile){
            uint32_t tw = 0, tl = 0;
            TIFFGetField(probe.get(), TIFFTAG_TILEWIDTH, &tw);
            TIFFGetField(probe.get(), TIFFTAG_TILELENGTH, &tl);
            units = (tw && tl) ? ((x + tw - 1)/tw)*((y + tl - 1)/tl) : 1;
        }
        if(compression && compression != COMPRESSION_NONE){
            // Rounds of `threads` pieces with every slice cut into p.
            auto rounds = [&](uint64_t p){ return (double)((z*p + threads - 1)/threads); };
            const uint64_t pmax = std::min<uint64_t>(units, (kPiecesPerThread*threads + z - 1)/z);
            // Equal pieces (p divides the strips, or each piece has 8 or more,
            // so the remainder hardly matters) take rounds(p)/p slices' time.
            uint64_t best = 1;
            for(uint64_t p = 2; p <= pmax; p++)
                if((units % p == 0 || units >= 8*p) && rounds(p)/p < rounds(best)/best - 1e-9) best = p;
            if(rounds(1) + 1e-9 < 1.2*rounds(best)/best) best = 1;
            // Unequal pieces take as long as the largest. With equal pieces
            // only, slices of a prime number of strips stayed whole: cpp-tiff
            // writes 25 slices of 2048 x 2048 with 11 strips each, which 24
            // threads read 1.45-1.65x faster in 6 pieces. Where unequal pieces
            // only tied with equal ones, reads took up to 20% longer, so they
            // are used when predicted 1.2x faster.
            auto span = [&](uint64_t p){ return rounds(p)*(double)((units + p - 1)/p)/(double)units; };
            uint64_t uneven = best;
            for(uint64_t p = 2; p <= pmax; p++)
                if(span(p) < span(uneven) - 1e-9) uneven = p;
            if(span(best) + 1e-9 >= 1.2*span(uneven)) best = uneven;
            parts = best;
        }
    }
    // At most one thread per slice (or piece) reads, so a short stack does not
    // open the file once for every core. The team is still every thread, the
    // others only waiting at the end: libgomp ends the threads a smaller team
    // leaves out and starts them again for the next larger one, which made a
    // loop reading 4- and 12-slice stacks in turn 1.2-1.3x as slow on 24 and 48
    // cores.
    const int32_t team = (int32_t)std::max<uint64_t>(1, std::min<uint64_t>(threads, z*parts));
    const int32_t pool = (int32_t)std::max<uint64_t>(threads, (uint64_t)team);

    uint8_t errBak = 0;
    std::atomic<uint8_t> err{0};
    std::atomic<uint64_t> outSamples{wantSamples};
    char errString[10000];
#ifdef __linux__
    // Blocks for the work-stealing schedule below: block b covers slices
    // [front, back) relative to startSlice, packed as front << 32 | back so one
    // compare-and-swap updates both ends.
    std::unique_ptr<std::atomic<uint64_t>[]> blocks(new std::atomic<uint64_t>[team]);
    for(int32_t b = 0; b < team; b++)
        blocks[b].store(((z*(uint64_t)b/team) << 32) | (z*(uint64_t)(b + 1)/team));
    bool uncompressedStack = false;   // set by one thread below, read by all
#endif
    // Each thread opens the file once and reads whichever slices it is handed.
    #pragma omp parallel num_threads(pool)
    {
        const int32_t w = omp_get_thread_num();
        const bool reader = w < team;
        uint8_t outCounter = 0;
        TiffPtr tif(reader ? openReaderTiff(fileName) : nullptr);   // RAII: TIFFClose on every exit path
        while(reader && !tif){
            tif.reset(openReaderTiff(fileName));
            if(outCounter == 3){
                #pragma omp critical
                {
                    err = 1;
                    sprintf(errString,"Thread %d: TIFFOpen failed for \"%s\"\n",w,fileName);
                }
                break;
            }
            outCounter++;
        }

        char why[160];
        if(tif && otherType(tif.get(), wantFormat, why, sizeof why)){
            #pragma omp critical
            {
                err = 1;   // (which ends every reader)
                strcpy(errString, why);
            }
        }

        // Samples per pixel (1=grayscale, 3=RGB, 4=RGBA). xs is the interleaved
        // row width in samples; xs==x when grayscale, so those paths are unchanged.
        const uint64_t samples = tif ? samplesOfOutput(tif.get(), outSamples) : 1;
        const uint64_t xs = x * samples;
        const uint64_t sliceBytes = y*xs*bytes;
        // Planar color stores each color as its own image (see readPlanarStrips),
        // so a strip row holds one sample per pixel.
        const bool planar = tif && planesOf(tif.get()) > 1;
        const uint64_t stripRowBytes = (planar ? x : xs)*bytes;

        // Tiled TIFFs store sub-rectangles instead of full-width strips.
        const bool tiled = tif && TIFFIsTiled(tif.get());
        uint32_t tw = 0, tl = 0;
        uint64_t tileBufBytes = 0, tilesAcross = 0, tilesDown = 0;
        if(tiled){
            TIFFGetField(tif.get(), TIFFTAG_TILEWIDTH, &tw);
            TIFFGetField(tif.get(), TIFFTAG_TILELENGTH, &tl);
            // (by its tags, not TIFFTileSize: the other directories' tiles are read by it too, and a first directory of
            // YCbCr colors with subsampled chroma, which only a read without it gets past, gives half of theirs)
            uint64_t whole = 0;
            const bool fits = !__builtin_mul_overflow((uint64_t)tw*tl, (planar ? 1 : samples)*bytes, &whole) && whole <= (uint64_t)INT64_MAX;
            const int64_t tileBytes = fits ? (int64_t)whole : 0;
            // Bail out rather than divide by zero below or read nothing at all.
            if(!tw || !tl || tileBytes <= 0){
                #pragma omp critical
                {
                    err = 1;
                    sprintf(errString,"Thread %d: tiled image has invalid tile geometry\n",w);
                }
            }
            else{
                tileBufBytes = (uint64_t)tileBytes;
                tilesAcross = (x + tw - 1) / tw;
                tilesDown = (y + tl - 1) / tl;
            }
        }

        // One scratch buffer per thread, reused for every slice it reads. Tiles
        // always decode into it; strips only on the flip path or when planar,
        // since the no-flip path decodes each chunky strip straight into the
        // output. The flip path decodes runs of strips into it and transposes
        // each run at once (see stripsPerTranspose); a planar no-flip read keeps
        // a run of every color in it to interleave. new[] (not vector or
        // make_unique) keeps it RAII-owned without zero-filling before the read.
        const bool buffered = flipXY || planar;
        const uint64_t bufferPlanes = (planar && !flipXY) ? samples : 1;
        const int64_t nStrips = (int64_t)((y + stripSize - 1) / stripSize);   // per color when planar
        const int64_t run = (!tiled && buffered) ? std::max<int64_t>(1, std::min<int64_t>(stripsPerTranspose(stripSize, stripRowBytes), nStrips)) : 1;
        // Uncompressed slices are read with one call per slice (no-flip) or per
        // ~1 MB block (flip, planar); see readRawStrips. A planar no-flip block
        // holds every color in that 1 MB: with 1 MB per color the buffer left
        // the L2 cache and those reads took 1.7x as long as chunky RGB. Sized
        // from the first directory.
        const bool rawCandidate = tif && !tiled && rawStripsOK(tif.get(), stripSize, stripRowBytes);
        const int64_t rawRun = buffered ? std::max<int64_t>(run, std::min<int64_t>(nStrips, (int64_t)std::max<uint64_t>(1, rawFlipBlockBytes / (stripSize*stripRowBytes*bufferPlanes))))
                                        : nStrips;
        const uint64_t blockBytes = (uint64_t)(rawCandidate ? rawRun : run)*stripSize*stripRowBytes;
        std::unique_ptr<uint8_t[]> buffer;
        std::vector<uint8_t> lzwRaw;   // stored bytes of an LZW strip or tile (readEncodedStrip)
        if(reader && tiled && tileBufBytes) buffer.reset(new uint8_t[tileBufBytes]);
        else if(reader && !tiled && buffered) buffer.reset(new uint8_t[bufferPlanes*blockBytes]);

        // Strips (per color when planar) or tiles in a slice; readPart takes a
        // range of them.
        const int64_t units = tiled ? (int64_t)(tilesAcross*tilesDown) : nStrips;
        // What every directory read is compared with (see DirPlan)
        const DirPlan plan{x, y, bits, samples, stripSize, tw, tl, tiled, planar, tif ? formatOf(tif.get()) : (uint16_t)SAMPLEFORMAT_UINT};

        // Read strips (or tiles) [uBegin, uEnd) of one slice into their place
        // in the output.
        auto readPart = [&](int64_t dir, int64_t uBegin, int64_t uEnd){
            if(err) return;
            // (only readers are handed slices; one whose open failed set err)
            if(!tif){
                #pragma omp critical
                {
                    err = 1;
                    sprintf(errString,"Thread %d: handed a slice without a file handle\n",w);
                }
                return;
            }

            // (this slice's output)
            uint8_t* const slice = out.at((uint64_t)(dir - (int64_t)startSlice), sliceBytes);
            // A fresh handle is already on directory 0, and TIFFSetDirectory
            // would read it again. (A TIFFSetDirectory that fails leaves the handle
            // on the directory it could not read, half read: the current directory
            // says nothing then, and the read fails.)
            if((int64_t)TIFFCurrentDirectory(tif.get()) != dir && !setDirectoryWithRetry(tif.get(), (uint64_t)dir, offsets)){
                #pragma omp critical
                {
                    err = 1;
                    sprintf(errString,"Thread %d: Directory %ld cannot be read\n",w,(long)dir);
                }
                return;
            }
            // A directory unlike the first: one that does not fit the output
            // fails the read, and one laid out otherwise is read by its own
            // layout, whole, by the thread handed the slice's first piece.
            const DirFit fit = compareDirectory(tif.get(), plan);
            if(fit == DirFit::none){
                #pragma omp critical
                {
                    err = 1;
                    describeMisfit(errString, sizeof errString, tif.get(), (uint64_t)dir, plan);
                }
                return;
            }
            if(fit == DirFit::otherLayout){
                const int64_t failed = uBegin ? -1 : readOwnLayout(tif.get(), slice, x, y, bits, samples, flipXY, lzwRaw);
                if(failed >= 0){
                    #pragma omp critical
                    {
                        // (strips can be read again by scanlines; tiles not)
                        if(!TIFFIsTiled(tif.get())) errBak = 1;
                        err = 1;
                        sprintf(errString,"Thread %d: Strip or tile %ld of directory %ld cannot be read\n",w,(long)failed,(long)dir);
                    }
                }
                return;
            }

            if(tiled){
                int64_t failedTile = -1;
                if(readTilesInto(tif.get(), buffer.get(), (int64_t)tileBufBytes, slice,
                                 (int64_t)x, (int64_t)y, (int64_t)bits, (int64_t)samples, planar,
                                 (int64_t)tw, (int64_t)tl, (int64_t)tilesAcross,
                                 uBegin, uEnd,
                                 0, flipXY, &failedTile, lzwRaw)){
                    #pragma omp critical
                    {
                        // No errBak: the scanline fallback cannot read tiled images.
                        err = 1;
                        sprintf(errString,"Thread %d: Tile %ld cannot be read\n",w,(long)failedTile);
                    }
                }
                return;
            }

            const bool raw = rawCandidate && rawStripsOK(tif.get(), stripSize, stripRowBytes);
            const int64_t step = raw ? rawRun : run;
            if(planar){
                const int64_t failedStrip = readPlanarStrips(tif.get(), buffer.get(), blockBytes, slice, x, y, bits, samples, stripSize,
                                                             uBegin, uEnd, step, raw, 0, flipXY, lzwRaw);
                if(failedStrip >= 0){
                    #pragma omp critical
                    {
                        errBak = 1;
                        err = 1;
                        sprintf(errString,"Thread %d: Strip %ld cannot be read\n",w,(long)failedStrip);
                    }
                }
                return;
            }
            for(int64_t first = uBegin; first < uEnd; first += step)
            {
                const int64_t last = std::min<int64_t>(first + step, uEnd);
                uint8_t* blockDst = flipXY ? buffer.get() : slice + first*stripSize*xs*bytes;
                if(!(raw && readRawStrips(tif.get(), first, last, 0, stripSize, y, xs*bytes, bits, blockDst)))
                for(int64_t i = first; i < last; i++){
                    // No-flip: decode the strip straight into the output array (no
                    // bounce buffer, no full-image memcpy). Flip: decode into the
                    // buffer and transpose below.
                    void* stripDst = flipXY
                        ? static_cast<void*>(buffer.get() + (i - first)*stripSize*xs*bytes)
                        : static_cast<void*>(slice + i*stripSize*xs*bytes);
                    int64_t cBytes = readEncodedStrip(tif.get(), (uint32_t)i, stripDst, stripSize*xs*bytes, lzwRaw);
                    if(cBytes < 0){
                        #pragma omp critical
                        {
                            errBak = 1;
                            err = 1;
                            sprintf(errString,"Thread %d: Strip %ld cannot be read\n",w,(long)i);
                        }
                        return;
                    }
                }
                if(!flipXY){
                    continue;
                }
                // Flip x/y into the column-major MATLAB output with a cache-
                // blocked transpose (see flipTransposeStrip). stripRows handles
                // a partial final strip of the image.
                const int64_t rowOff = first*stripSize;
                const int64_t stripRows = std::min<int64_t>((last - first)*(int64_t)stripSize, (int64_t)y - rowOff);
                if(samples == 1){
                    switch(bits){
                        case 8:
                            flipTransposeStrip<uint8_t>(reinterpret_cast<uint8_t*>(slice), buffer.get(), x,y,stripRows,rowOff,0);
                            break;
                        case 16:
                            flipTransposeStrip<uint16_t>(reinterpret_cast<uint16_t*>(slice), reinterpret_cast<uint16_t*>(buffer.get()), x,y,stripRows,rowOff,0);
                            break;
                        case 32:
                            flipTransposeStrip<float>(reinterpret_cast<float*>(slice), reinterpret_cast<float*>(buffer.get()), x,y,stripRows,rowOff,0);
                            break;
                        case 64:
                            flipTransposeStrip<double>(reinterpret_cast<double*>(slice), reinterpret_cast<double*>(buffer.get()), x,y,stripRows,rowOff,0);
                            break;
                    }
                } else {
                    switch(bits){
                        case 8:
                            flipTransposeStripRGB<uint8_t>(reinterpret_cast<uint8_t*>(slice), buffer.get(), x,y,stripRows,rowOff,0,samples);
                            break;
                        case 16:
                            flipTransposeStripRGB<uint16_t>(reinterpret_cast<uint16_t*>(slice), reinterpret_cast<uint16_t*>(buffer.get()), x,y,stripRows,rowOff,0,samples);
                            break;
                        case 32:
                            flipTransposeStripRGB<float>(reinterpret_cast<float*>(slice), reinterpret_cast<float*>(buffer.get()), x,y,stripRows,rowOff,0,samples);
                            break;
                        case 64:
                            flipTransposeStripRGB<double>(reinterpret_cast<double*>(slice), reinterpret_cast<double*>(buffer.get()), x,y,stripRows,rowOff,0,samples);
                            break;
                    }
                }
            }
        };
        auto readOne = [&](int64_t dir){ readPart(dir, 0, units); };

        // Pieces of slices (see parts above), handed out one at a time on Linux
        // like whole compressed slices below, and in contiguous blocks
        // elsewhere: the first piece of every slice, then the second, and so
        // on. In the flip layout each piece of a slice writes to all of the
        // slice's output pages, so this way the pieces read at the same time
        // are of different slices rather than all faulting in the same pages.
        if(parts > 1){
            const int64_t items = (int64_t)(z*parts), perSlice = (int64_t)parts, slices = (int64_t)z;
            auto readItem = [&](int64_t k){
                const int64_t piece = k / slices;
                readPart((int64_t)startSlice + k % slices, units*piece/perSlice, units*(piece + 1)/perSlice);
            };
            // Fewer pieces than threads: one each, to the readers.
            if(team < pool){
                #pragma omp for schedule(static, 1)
                for(int64_t k = 0; k < items; k++) readItem(k);
            }
            else{
#ifdef __linux__
                #pragma omp for schedule(dynamic, 1)
#else
                #pragma omp for schedule(static)
#endif
                for(int64_t k = 0; k < items; k++) readItem(k);
            }
        }
        else{
            // On Linux, once there are more slices than threads:
            // - Compressed stacks hand slices out one at a time, so a thread that
            //   decodes slowly does not hold up the whole read. With the unmapped
            //   reads (openReaderTiff) that cut read time by 21-34% on our
            //   benchmarks.
            // - Uncompressed slices take about the same time each, so each thread
            //   reads its own contiguous block front to back and then takes slices
            //   from the back of other blocks. One at a time made every thread walk
            //   the whole IFD chain (libtiff can only step forward to a directory it
            //   has not seen); on NFS, where every step is a read call, that alone
            //   kept 1000-slice uncompressed stacks 6-10% behind v1.6.2, while
            //   contiguous blocks matched or beat it.
            // With no more slices than threads each thread simply takes one.
            // Elsewhere each thread keeps one contiguous block, as before: with a
            // memory-mapped file the balancing was no faster on macOS.
#ifdef __linux__
            #pragma omp single
            {
                uint16_t comp = COMPRESSION_NONE;
                if(tif) TIFFGetFieldDefaulted(tif.get(), TIFFTAG_COMPRESSION, &comp);
                uncompressedStack = tif && comp == COMPRESSION_NONE;
            }
            if(z > (uint64_t)team && uncompressedStack){
                // Take one slice from the front (owner) or the back (thief) of block b.
                auto take = [&](int32_t b, bool front, uint64_t& slice){
                    uint64_t cur = blocks[b].load();
                    for(;;){
                        const uint64_t f = cur >> 32, e = cur & 0xFFFFFFFFu;
                        if(f >= e) return false;
                        const uint64_t next = front ? ((f + 1) << 32) | e : (f << 32) | (e - 1);
                        if(blocks[b].compare_exchange_weak(cur, next)){ slice = front ? f : e - 1; return true; }
                    }
                };
                // libtiff remembers the offset of every IFD a handle has stepped
                // over, so jumping back to a slice at or below the furthest one this
                // thread has read is free, while going past it walks the chain.
                // Thieves therefore pick the block whose last slice is cheapest to
                // reach, and the fullest block among equally cheap ones.
                uint64_t slice, reached = 0;
                while(!err && take(w, true, slice)){ readOne((int64_t)(startSlice + slice)); reached = std::max(reached, slice); }
                while(!err){
                    int32_t victim = -1; uint64_t bestCost = UINT64_MAX, bestLeft = 0;
                    for(int32_t b = 0; b < team; b++){
                        const uint64_t cur = blocks[b].load(), f = cur >> 32, e = cur & 0xFFFFFFFFu;
                        if(e <= f) continue;
                        const uint64_t cost = e - 1 <= reached ? 0 : e - 1 - reached;
                        if(cost < bestCost || (cost == bestCost && e - f > bestLeft)){ bestCost = cost; bestLeft = e - f; victim = b; }
                    }
                    if(victim < 0) break;
                    if(take(victim, false, slice)){ readOne((int64_t)(startSlice + slice)); reached = std::max(reached, slice); }
                }
            }
            else if(z > (uint64_t)team){
                #pragma omp for schedule(dynamic, 1)
                for(int64_t dir = (int64_t)startSlice; dir < (int64_t)(startSlice+z); dir++) readOne(dir);
            }
            else
#endif
            {
                // (contiguous blocks; with no more slices than threads, slice k
                // goes to thread k, a reader)
                #pragma omp for schedule(static)
                for(int64_t dir = (int64_t)startSlice; dir < (int64_t)(startSlice+z); dir++) readOne(dir);
            }
        }
    }
    if(err){
        if(errBak) return readTiffParallelBakAt(x, y, z, fileName, out, bits, startSlice, flipXY, offsets, outSamples, wantFormat);
        else {
			printf("%s", errString);
		}
    }
	return err;
}

// Backup method in case there are errors reading strips of a single image:
// re-read it a scanline at a time. Compressed strips can only be decoded from
// their first row, so workers split the image by whole strips and read each
// one in row order. Reports an error if a row still cannot be read rather than
// leaving it unwritten.
CPPTIFF_API uint8_t readTiffParallel(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint64_t stripSize, uint8_t flipXY, uint16_t compression){
    // (in a child made by fork(), on the thread that forked: see forksafety.h)
    if(cpptiff_fork::needRegionThread()){
        uint8_t r = 1;
        cpptiff_fork::onRegionThread([&]{ r = readTiffParallelAt(x, y, z, fileName, SliceOut{tiff, nullptr}, bits, startSlice, stripSize, flipXY, compression, nullptr, 0); });
        return r;
    }
    return readTiffParallelAt(x, y, z, fileName, SliceOut{tiff, nullptr}, bits, startSlice, stripSize, flipXY, compression, nullptr, 0);
}

static uint8_t readTiffParallel2DBakAt(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint8_t flipXY,
                                       const std::vector<uint64_t>* offsets, const uint64_t wantSamples, const uint16_t wantFormat = 0){
    (void)z;   // a single image
    uint64_t bytes = bits/8;
    uint32_t rowsPerStrip = 0;
    std::atomic<uint64_t> outSamples{wantSamples};
    uint16_t format0 = SAMPLEFORMAT_UINT;
    {
        TiffPtr probe(openReaderTiff(fileName));
        const uint64_t spp0 = probe ? samplesOfOutput(probe.get(), outSamples) : 1;
        if(probe) format0 = formatOf(probe.get());
        char other[160];
        if(probe && otherType(probe.get(), wantFormat, other, sizeof other)){
            printf("%s", other);
            return 1;
        }
        if(probe && setDirectoryWithRetry(probe.get(), startSlice, offsets)){
            // A directory that does not fit the output (the first's size and
            // pixels) fails the read: its scanlines would overflow the line
            // below, or the output.
            const DirPlan first{x, y, bits, spp0, 1, 0, 0, false, false, format0};
            if(compareDirectory(probe.get(), first) == DirFit::none){
                char why[512];
                describeMisfit(why, sizeof why, probe.get(), startSlice, first);
                printf("%s", why);
                return 1;
            }
            TIFFGetFieldDefaulted(probe.get(), TIFFTAG_ROWSPERSTRIP, &rowsPerStrip);
        }
    }
    if(!rowsPerStrip || rowsPerStrip > y) rowsPerStrip = (uint32_t)y;
    const uint64_t numStrips = (y + rowsPerStrip - 1) / rowsPerStrip;
    const int32_t numWorkers = (int32_t)std::max<uint64_t>(1, std::min<uint64_t>((uint64_t)omp_get_max_threads(), numStrips));
    const uint64_t stripsPerWorker = (numStrips + numWorkers - 1) / numWorkers;

    int32_t w;
    std::atomic<uint8_t> err{0};
    char errString[10000];
    // Every thread of the calling thread's team, one worker each (see
    // readTiffParallel2D).
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 1)
    for(w = 0; w < numWorkers; w++){
        if(err) continue;
        const uint64_t rowBegin = std::min<uint64_t>((uint64_t)w*stripsPerWorker*rowsPerStrip, y);
        const uint64_t rowEnd = std::min<uint64_t>(((uint64_t)w + 1)*stripsPerWorker*rowsPerStrip, y);
        if(rowBegin >= rowEnd) continue;

        TiffPtr tif(openReaderTiff(fileName));
        if(!tif){
            #pragma omp critical
            {
                err = 1;
                sprintf(errString,"Thread %d: File \"%s\" cannot be opened\n",w,fileName);
            }
            continue;
        }
        char why[160];
        if(otherType(tif.get(), format0, why, sizeof why)){
            #pragma omp critical
            {
                err = 1;
                strcpy(errString, why);
            }
            continue;
        }
        if(!setDirectoryWithRetry(tif.get(), startSlice, offsets)){
            #pragma omp critical
            {
                err = 1;
                sprintf(errString,"Thread %d: Directory %lu cannot be read\n",w,(unsigned long)startSlice);
            }
            continue;
        }
        // (of this worker's own open: the file may have been written again since the look above, and a scanline is as long as the
        // file's directory says, not as the caller's buffer)
        const uint64_t spp = samplesOfOutput(tif.get(), outSamples);
        const DirPlan own{x, y, bits, spp, 1, 0, 0, false, false, format0};
        if(compareDirectory(tif.get(), own) == DirFit::none){
            #pragma omp critical
            {
                err = 1;
                describeMisfit(errString, sizeof errString, tif.get(), startSlice, own);
            }
            continue;
        }
        const uint16_t planes = planesOf(tif.get());
        std::unique_ptr<uint8_t[]> line(new uint8_t[x*spp*bytes]);
        for(uint16_t p = 0; p < planes && !err; p++)
        for(uint64_t i = rowBegin; i < rowEnd; i++){
            if(TIFFReadScanline(tif.get(), line.get(), (uint32_t)i, p) < 0){
                #pragma omp critical
                {
                    err = 1;
                    sprintf(errString,"Thread %d: Row %lu cannot be read\n",w,(unsigned long)i);
                }
                break;
            }
            if(planes > 1) placePlanarScanline(tiff, line.get(), x, y, spp, p, bits, i, 0, flipXY);
            else placeScanline(tiff, line.get(), x, y, spp, bits, i, 0, flipXY);
        }
    }
    if(err){
        printf("%s", errString);
    }
    return err;
}


CPPTIFF_API uint8_t readTiffParallel2DBak(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint8_t flipXY){
    // (in a child made by fork(), on the thread that forked: see forksafety.h)
    if(cpptiff_fork::needRegionThread()){
        uint8_t r = 1;
        cpptiff_fork::onRegionThread([&]{ r = readTiffParallel2DBakAt(x, y, z, fileName, tiff, bits, startSlice, flipXY, nullptr, 0); });
        return r;
    }
    return readTiffParallel2DBakAt(x, y, z, fileName, tiff, bits, startSlice, flipXY, nullptr, 0);
}

// readTiffParallel2D, given where the directories start when the caller knows (TiffInfo::offsets)
static uint8_t readTiffParallel2DAt(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint64_t stripSize, uint8_t flipXY,
                                    const std::vector<uint64_t>* offsets, const uint64_t wantSamples, const uint16_t wantFormat = 0){
    int32_t numWorkers = omp_get_max_threads();
    uint64_t bytes = bits/8;

    int32_t w;
    std::atomic<uint8_t> err{0};
    uint8_t errBak = 0;
    char errString[10000];
    TIFF* tif = tiffOpenPath(fileName, openToRead);
    if(!tif){
        printf("File \"%s\" cannot be opened\n",fileName);
        return 1;
    }
    if(otherType(tif, wantFormat, errString, sizeof errString)){
        printf("%s", errString);
        TIFFClose(tif);
        return 1;
    }
    std::atomic<uint64_t> outSamples{wantSamples};
    const uint64_t samples = samplesOfOutput(tif, outSamples);   // 1=grayscale, 3=RGB, 4=RGBA (the output's)
    const uint16_t format = formatOf(tif);
    // The directory read, which must fit the output (the first directory's size
    // and pixels), is read by its own layout: the tags below, and the caller's
    // stripSize, were the first directory's, which read another laid out
    // otherwise as garbage (see DirPlan).
    uint64_t found = 0;   // (where the directory read starts, if the caller did not say)
    if(startSlice){
        knowDirectory(tif, startSlice, offsets);
        if(!offsets && (found = findDirectory(tif, startSlice))) _TIFFCheckDirNumberAndOffset(tif, (tdir_t)startSlice, found);
        if(startSlice > UINT32_MAX || !TIFFSetDirectory(tif, (tdir_t)startSlice)){
            printf("File \"%s\": directory %llu cannot be read\n", fileName, (unsigned long long)startSlice);
            TIFFClose(tif);
            return 1;
        }
    }
    {
        const DirPlan first{x, y, bits, samples, 1, 0, 0, false, false, format};
        if(compareDirectory(tif, first) == DirFit::none){
            char why[512];
            describeMisfit(why, sizeof why, tif, startSlice, first);
            printf("%s", why);
            TIFFClose(tif);
            return 1;
        }
    }
    uint32_t rowsPerStrip = 0;
    TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rowsPerStrip);
    // More rows per strip than the image has is one strip (see readTiffParallel).
    stripSize = std::max<uint64_t>(1, std::min<uint64_t>(rowsPerStrip, y));
    uint64_t stripsPerDir = (uint64_t)ceil((double)y/(double)stripSize);
    int32_t batchSize = (stripsPerDir-1)/numWorkers+1;
    const uint64_t xs = x * samples;       // interleaved row width (xs==x when grayscale)
    // Planar color: each color is its own image, one sample per pixel per row,
    // read through the buffer in both layouts (see readPlanarStrips).
    const bool planar = planesOf(tif) > 1;
    const uint64_t stripRowBytes = (planar ? x : xs)*bytes;
    const bool buffered = flipXY || planar;

    // Tiled TIFFs store sub-rectangles instead of full-width strips. A single 2D
    // image is one directory, so here the workers are split across tiles.
    const bool tiled = TIFFIsTiled(tif);
    uint32_t tw = 0, tl = 0;
    uint64_t tileBufBytes = 0, tilesAcross = 0, tilesDown = 0, numTiles = 0;
    if(tiled){
        TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
        TIFFGetField(tif, TIFFTAG_TILELENGTH, &tl);
        const int64_t tileBytes = (int64_t)TIFFTileSize(tif);
        // Bail out rather than divide by zero below or read nothing at all.
        if(!tw || !tl || tileBytes <= 0){
            printf("Tiled image \"%s\" has invalid tile geometry\n",fileName);
            TIFFClose(tif);
            return 1;
        }
        tileBufBytes = (uint64_t)tileBytes;
        tilesAcross = (x + tw - 1) / tw;
        tilesDown = (y + tl - 1) / tl;
        numTiles = tilesAcross * tilesDown;
    }
    const int32_t tileBatch = tiled ? (int32_t)((numTiles-1)/numWorkers+1) : 0;

    // Only as many workers as there are strips or tiles to read: a small image
    // has just a few, and every extra worker opened the file and selected its
    // directory for nothing. The team is still every thread (one worker each,
    // the rest wait at the end): libgomp ends the threads a smaller team leaves
    // out and starts them again for the next larger one, which made a loop
    // reading two image sizes in turn twice as slow on 48 cores.
    // (what each worker's own open is held to: this one's, layout and all, as the strips or tiles are handed out by it)
    const DirPlan plan{x, y, bits, samples, stripSize, tw, tl, tiled, planar, format};
    const uint64_t workItems = tiled ? numTiles : stripsPerDir;
    const uint64_t perWorker = tiled ? (uint64_t)tileBatch : (uint64_t)batchSize;
    const int32_t activeWorkers = (int32_t)std::max<uint64_t>(1, std::min<uint64_t>((uint64_t)numWorkers, (workItems + perWorker - 1) / perWorker));
    // The first worker, which runs on this thread, reads through the handle opened above, already on the directory: another
    // open cost as much as the rest of a small image's read.
    TIFF* const firstHandle = tif;
    #pragma omp parallel for num_threads(numWorkers) schedule(static, 1)
    for(w = 0; w < activeWorkers; w++){

        uint8_t outCounter = 0;
        TIFF* tif = w ? openReaderTiff(fileName) : firstHandle;
        while(!tif){
            tif = openReaderTiff(fileName);
            if(outCounter == 3){
                #pragma omp critical
                {
                    err = 1;
                    sprintf(errString,"Thread %d: File \"%s\" cannot be opened\n",w,fileName);
                }
                break;
            }
            outCounter++;
        }

        if(!tif) continue;   // err is already set; never hand libtiff a null handle
        char why[160];   // (the first worker's handle, the call's own, was looked at where it was opened, and may be on another directory by now)
        const bool other = w && otherType(tif, format, why, sizeof why);
        // This worker's strips. The flip path decodes runs of them into the
        // buffer and transposes each run at once (see stripsPerTranspose).
        const int64_t sBegin = (int64_t)w*batchSize;
        const int64_t sEnd = std::min<int64_t>(sBegin + batchSize, (int64_t)stripsPerDir);
        const int64_t run = (!tiled && buffered) ? std::max<int64_t>(1, std::min<int64_t>(stripsPerTranspose(stripSize, stripRowBytes), sEnd - sBegin)) : 1;
        // A fresh handle is already on directory 0, and TIFFSetDirectory would
        // read it again.
        // (one that fails leaves the handle on that directory, half read)
        if(w && found) _TIFFCheckDirNumberAndOffset(tif, (tdir_t)startSlice, found);
        if(other){
            #pragma omp critical
            {
                err = 1;
                strcpy(errString, why);
            }
        }
        else if(TIFFCurrentDirectory(tif) != (tdir_t)startSlice && !setDirectoryWithRetry(tif, startSlice, offsets)){
            #pragma omp critical
            {
                err = 1;
                sprintf(errString,"Thread %d: Directory %lu cannot be read\n",w,(unsigned long)startSlice);
            }
        }
        // (once, before the first strip: the file may have been written again since the open above)
        else if(compareDirectory(tif, plan) != DirFit::same){
            #pragma omp critical
            {
                err = 1;
                sprintf(errString,"Thread %d: Directory %lu is not the one it was when the read began: the file was changed\n",w,(unsigned long)startSlice);
            }
        }
        // An uncompressed image reads this worker's strips with one call
        // (no-flip) or per ~1 MB block (flip, planar); see readRawStrips.
        const bool raw = !tiled && rawStripsOK(tif, stripSize, stripRowBytes);
        const uint64_t bufferPlanes = (planar && !flipXY) ? samples : 1;
        const int64_t step = !raw ? run
            : buffered ? std::max<int64_t>(run, std::min<int64_t>(sEnd - sBegin, (int64_t)std::max<uint64_t>(1, rawFlipBlockBytes / (stripSize*stripRowBytes*bufferPlanes))))
                       : std::max<int64_t>(1, sEnd - sBegin);
        // Tiles always decode into the buffer; chunky strips only on the flip
        // path, since the no-flip path decodes each strip straight into the
        // output. A planar no-flip read keeps a block of every color.
        const uint64_t blockBytes = (uint64_t)step*stripSize*stripRowBytes;
        void* buffer = (tiled || buffered) ? malloc(tiled ? tileBufBytes : bufferPlanes*blockBytes) : NULL;
        std::vector<uint8_t> lzwRaw;
        if(tiled){
            int64_t tStart = (int64_t)w*tileBatch;
            int64_t tEnd = tStart + tileBatch;
            if(tEnd > (int64_t)numTiles) tEnd = (int64_t)numTiles;
            int64_t failedTile = -1;
            if(!err && tStart < tEnd &&
               readTilesInto(tif, (uint8_t*)buffer, (int64_t)tileBufBytes, tiff,
                             (int64_t)x, (int64_t)y, (int64_t)bits, (int64_t)samples, planar,
                             (int64_t)tw, (int64_t)tl, (int64_t)tilesAcross,
                             tStart, tEnd, 0, flipXY, &failedTile, lzwRaw)){
                #pragma omp critical
                {
                    // No errBak: the scanline fallback cannot read tiled images.
                    err = 1;
                    sprintf(errString,"Thread %d: Tile %ld cannot be read\n",w,(long)failedTile);
                }
            }
        }
        else if(planar){
            const int64_t failedStrip = (!err && sBegin < sEnd)
                ? readPlanarStrips(tif, static_cast<uint8_t*>(buffer), blockBytes, tiff, x, y, bits, samples, stripSize, sBegin, sEnd, step, raw, 0, flipXY, lzwRaw)
                : -1;
            if(failedStrip >= 0){
                #pragma omp critical
                {
                    errBak = 1;
                    err = 1;
                    sprintf(errString,"Thread %d: Strip %ld cannot be read\n",w,(long)failedStrip);
                }
            }
        }
        else for(int64_t first = sBegin; first < sEnd && !err; first += step){
            const int64_t last = std::min<int64_t>(first + step, sEnd);
            uint8_t* blockDst = flipXY ? static_cast<uint8_t*>(buffer) : static_cast<uint8_t*>(tiff) + first*stripSize*xs*bytes;
            if(!(raw && readRawStrips(tif, first, last, 0, stripSize, y, xs*bytes, bits, blockDst)))
            for(int64_t i = first; i < last; i++){
                // No-flip: decode the strip straight into the output, as the 3D
                // path does. Flip: decode into the buffer and transpose below.
                void* stripDst = flipXY
                    ? static_cast<void*>(static_cast<uint8_t*>(buffer) + (i - first)*stripSize*xs*bytes)
                    : static_cast<void*>(static_cast<uint8_t*>(tiff) + i*stripSize*xs*bytes);
                int64_t cBytes = readEncodedStrip(tif, (uint32_t)i, stripDst, stripSize*xs*bytes, lzwRaw);
                if(cBytes < 0){
                    #pragma omp critical
                    {
                        errBak = 1;
                        err = 1;
                        sprintf(errString,"Thread %d: Strip %ld cannot be read\n",w,(long)i);
                    }
                    break;
                }
            }
            if(!flipXY || err) continue;
            // Same cache-blocked transpose as the 3D path, single image so
            // the slice offset is 0. samples==1 keeps the grayscale path.
            const int64_t rowOff = first*stripSize;
            const int64_t stripRows = std::min<int64_t>((last - first)*(int64_t)stripSize, (int64_t)y - rowOff);
            if(samples == 1){
                switch(bits){
                    case 8:
                        flipTransposeStrip<uint8_t>((uint8_t*)tiff,(uint8_t*)buffer,x,y,stripRows,rowOff,0);
                        break;
                    case 16:
                        flipTransposeStrip<uint16_t>((uint16_t*)tiff,(uint16_t*)buffer,x,y,stripRows,rowOff,0);
                        break;
                    case 32:
                        flipTransposeStrip<float>((float*)tiff,(float*)buffer,x,y,stripRows,rowOff,0);
                        break;
                    case 64:
                        flipTransposeStrip<double>((double*)tiff,(double*)buffer,x,y,stripRows,rowOff,0);
                        break;
                }
            } else {
                switch(bits){
                    case 8:
                        flipTransposeStripRGB<uint8_t>((uint8_t*)tiff,(uint8_t*)buffer,x,y,stripRows,rowOff,0,samples);
                        break;
                    case 16:
                        flipTransposeStripRGB<uint16_t>((uint16_t*)tiff,(uint16_t*)buffer,x,y,stripRows,rowOff,0,samples);
                        break;
                    case 32:
                        flipTransposeStripRGB<float>((float*)tiff,(float*)buffer,x,y,stripRows,rowOff,0,samples);
                        break;
                    case 64:
                        flipTransposeStripRGB<double>((double*)tiff,(double*)buffer,x,y,stripRows,rowOff,0,samples);
                        break;
                }
            }
        }
        free(buffer);
        if(w) TIFFClose(tif);
    }
    // (the first worker's handle too: left open, it leaked with each 2D read and kept the file locked on Windows)
    TIFFClose(tif);

    if(err) {
        if(errBak) return readTiffParallel2DBakAt(x, y, z, fileName, tiff, bits, startSlice, flipXY, offsets, samples, format);
        else printf("%s", errString);
    }
	return err;
}


CPPTIFF_API uint8_t readTiffParallel2D(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint64_t stripSize, uint8_t flipXY){
    // (in a child made by fork(), on the thread that forked: see forksafety.h)
    if(cpptiff_fork::needRegionThread()){
        uint8_t r = 1;
        cpptiff_fork::onRegionThread([&]{ r = readTiffParallel2DAt(x, y, z, fileName, tiff, bits, startSlice, stripSize, flipXY, nullptr, 0); });
        return r;
    }
    return readTiffParallel2DAt(x, y, z, fileName, tiff, bits, startSlice, stripSize, flipXY, nullptr, 0);
}

// Bytes each thread reads at a time from an ImageJ stack, in whole rows. A 40 GB
// stack read from VAST with 48 threads took as long with 4 MB as with 16 MB
// (cold 7.2 and 7.6 s, warm 2.5 and 2.3 s), and a flip read transposes each
// block from a buffer of this size.
static const uint64_t imageJBlockBytes = (uint64_t)4 << 20;

// Rows [r0, r0 + rows) of output slice k, read into buf in the file's row-major
// layout, transposed into the column-major (y, x[, c], z) MATLAB output. Bit
// copies, so the sample format does not matter.
template <typename T>
static void flipImageJBlockT(void* out, const uint8_t* buf, int64_t x, int64_t y, int64_t rows, int64_t r0,
                             int64_t sliceOff, int64_t samples){
    if(samples == 1) flipTransposeStrip<T>(static_cast<T*>(out), reinterpret_cast<const T*>(buf), x, y, rows, r0, sliceOff);
    else flipTransposeStripRGB<T>(static_cast<T*>(out), reinterpret_cast<const T*>(buf), x, y, rows, r0, sliceOff, samples);
}

static void flipImageJBlock(void* out, const uint8_t* buf, uint64_t x, uint64_t y, uint64_t rows, uint64_t r0,
                            uint64_t k, uint64_t samples, uint64_t bytes){
    const int64_t sliceOff = (int64_t)(k*x*y*samples);
    switch(bytes){
        case 1: flipImageJBlockT<uint8_t>(out, buf, (int64_t)x, (int64_t)y, (int64_t)rows, (int64_t)r0, sliceOff, (int64_t)samples); break;
        case 2: flipImageJBlockT<uint16_t>(out, buf, (int64_t)x, (int64_t)y, (int64_t)rows, (int64_t)r0, sliceOff, (int64_t)samples); break;
        case 4: flipImageJBlockT<uint32_t>(out, buf, (int64_t)x, (int64_t)y, (int64_t)rows, (int64_t)r0, sliceOff, (int64_t)samples); break;
        case 8: flipImageJBlockT<uint64_t>(out, buf, (int64_t)x, (int64_t)y, (int64_t)rows, (int64_t)r0, sliceOff, (int64_t)samples); break;
    }
}

// a*b into p, or false when it does not fit in 64 bits
static inline bool mulFits(uint64_t a, uint64_t b, uint64_t &p){
    if(a && b > ~0ull/a) return false;
    p = a*b;
    return true;
}

// Reading images saved by ImageJ. ImageJ writes a stack as one directory and
// then every slice, uncompressed and back to back, so the slices are read
// straight from the file. Each thread opens the file itself and reads its own
// contiguous run of the stack, in blocks of whole rows, with positioned reads
// through libtiff's read procs (read() on Linux and macOS, ReadFile on Windows),
// swapping the bytes of each block while it is in cache. A flip read reads each
// block into a per-thread buffer and transposes it into the output from there.
// One thread used to read the whole stack, a second pass then swapped it, and
// a flip read made a copy of the whole stack to transpose it from: a 40 GB
// stack took 48.9 s to read from VAST cold and 21.1 s warm.
static uint8_t readTiffParallelImageJAt(uint64_t x, uint64_t y, uint64_t z, const char* fileName, const SliceOut& out, uint64_t bits, uint64_t startSlice, uint8_t flipXY,
                                        uint64_t wantSamples){
    // ("m": the reads below go through read procs, so a memory map would go unused)
    TiffPtr tif(tiffOpenPath(fileName, "rm"));
    if(!tif){
        printf("File \"%s\" cannot be opened\n", fileName);
        return 1;
    }
    uint64_t* offsets = NULL;
    TIFFGetField(tif.get(), TIFFTAG_STRIPOFFSETS, &offsets);
    if(!offsets){
        printf("Could not get offsets from the tiff file\n");
        return 1;
    }
    if(const char* what = unreadable(tif.get(), formatOf(tif.get()), fileName)){
        printf("Directory 0 holds %s, which cpp-tiff does not read\n", what);
        return 1;
    }
    const uint64_t dataOffset = offsets[0];
    // ImageJ RGB stacks are chunky interleaved (spp=3), so every size below
    // scales by samples. Grayscale (samples==1) is unchanged.
    uint16_t spp = 1;
    TIFFGetFieldDefaulted(tif.get(), TIFFTAG_SAMPLESPERPIXEL, &spp);
    // (the output was sized for wantSamples, read from the file when it was opened before, unless it is 0: a file
    // replaced in between with more samples would be written past it)
    if(wantSamples && spp != wantSamples){
        printf("File \"%s\" has %u samples per pixel, not the %llu it had when its size was read\n", fileName, (unsigned)spp,
               (unsigned long long)wantSamples);
        return 1;
    }
    const uint64_t samples = spp, bytes = bits/8;
    // The reads bypass libtiff, so bytes are swapped only when the file's byte
    // order differs from the host's (ImageJ itself writes big-endian, but other
    // programs write ImageJ-format files little-endian).
    const bool swap = bytes > 1 && TIFFIsByteSwapped(tif.get());
    const uint64_t fileSize = (uint64_t)TIFFGetSizeProc(tif.get())(TIFFClientdata(tif.get()));
    tif.reset();
    // (x < 2^32, samples < 2^16 and bytes <= 8, so a row's bytes fit in 64 bits; a slice's may not)
    const uint64_t rowBytes = x*samples*bytes;
    {
        uint64_t slice = 0, need = 0;
        const bool sized = mulFits(y, rowBytes, slice);
        if(sized && (!slice || !z)) return 0;
        // A stack cut short, as an interrupted copy leaves it, is an error rather
        // than the rest of the output left unread; so is data that starts past the
        // end, or whose end is past 2^64 (an offset near 2^64, or an images= count
        // or slices asked for whose bytes do not fit in 64 bits), checked without
        // the sum overflowing, which made such data wrap to a place inside the file.
        if(!sized || dataOffset > fileSize || startSlice + z < z || !mulFits(startSlice + z, slice, need) ||
           need > fileSize - dataOffset){
            printf("File \"%s\" ends before its image data does\n", fileName);
            return 1;
        }
    }
    // (fits in 64 bits, as checked above; a constant, as before the check, which the parallel region below reads
    // from its own copy: computed into a variable the check wrote, the region's machine code changed and the
    // MATLAB layout's reads of byte-swapped stacks took 1.12-1.16 times as long with 1 thread on 48-core nodes)
    const uint64_t sliceBytes = y*rowBytes;

    // Each slice is cut into blocks of equal numbers of rows (the last may have
    // fewer), and thread w reads blocks [blocks*w/team, blocks*(w+1)/team) in
    // file order: one sequential stream per thread.
    const uint64_t cuts = std::min<uint64_t>(y, std::max<uint64_t>(1, (sliceBytes + imageJBlockBytes - 1)/imageJBlockBytes));
    const uint64_t blockRows = (y + cuts - 1)/cuts, sliceBlocks = (y + blockRows - 1)/blockRows;
    const uint64_t blocks = z*sliceBlocks;
    // Every thread is in the team, those without blocks only waiting at the end
    // (see readTiffParallel: libgomp restarts the threads a smaller team leaves out).
    const int32_t pool = std::max(1, omp_get_max_threads());
    const uint64_t team = std::min<uint64_t>((uint64_t)pool, blocks);
    std::atomic<uint8_t> err{0};
    #pragma omp parallel num_threads(pool)
    {
        const uint64_t w = (uint64_t)omp_get_thread_num();
        if(w < team){
            TiffPtr own(tiffOpenPath(fileName, "rm"));
            for(int tries = 0; !own && tries < 3; tries++) own.reset(tiffOpenPath(fileName, "rm"));
            uint8_t none = 0;
            if(!own && err.compare_exchange_strong(none, 1))
                printf("Thread %d: TIFFOpen failed for \"%s\"\n", (int)w, fileName);
            std::vector<uint8_t> buffer(own && flipXY ? blockRows*rowBytes : 0);
            const uint64_t first = blocks*w/team, last = blocks*(w + 1)/team;
            for(uint64_t b = first; own && b < last && !err; b++){
                const uint64_t k = b/sliceBlocks, r0 = (b % sliceBlocks)*blockRows;
                const uint64_t rows = std::min<uint64_t>(blockRows, y - r0), n = rows*rowBytes;
                uint8_t* const slice = out.at(k, sliceBytes);
                uint8_t* dst = flipXY ? buffer.data() : slice + r0*rowBytes;
                const toff_t at = (toff_t)(dataOffset + (startSlice + k)*sliceBytes + r0*rowBytes);
                thandle_t h = TIFFClientdata(own.get());
                if(TIFFGetSeekProc(own.get())(h, at, SEEK_SET) != at || (uint64_t)TIFFGetReadProc(own.get())(h, dst, (tmsize_t)n) != n){
                    none = 0;
                    if(err.compare_exchange_strong(none, 1))
                        printf("File \"%s\" ends before its image data does\n", fileName);
                    break;
                }
                if(swap){
                    switch(bytes){
                        case 2: TIFFSwabArrayOfShort(reinterpret_cast<uint16_t*>(dst), (tmsize_t)(n/2)); break;
                        case 4: TIFFSwabArrayOfLong(reinterpret_cast<uint32_t*>(dst), (tmsize_t)(n/4)); break;
                        case 8: TIFFSwabArrayOfLong8(reinterpret_cast<uint64_t*>(dst), (tmsize_t)(n/8)); break;
                    }
                }
                if(flipXY) flipImageJBlock(slice, dst, x, y, rows, r0, 0, samples, bytes);
            }
        }
    }
    return err;
}

CPPTIFF_API uint8_t readTiffParallelImageJ(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint64_t stripSize, uint8_t flipXY){
    (void)stripSize;
    // (in a child made by fork(), on the thread that forked: see forksafety.h)
    if(cpptiff_fork::needRegionThread()){
        uint8_t r = 1;
        cpptiff_fork::onRegionThread([&]{ r = readTiffParallelImageJAt(x, y, z, fileName, SliceOut{tiff, nullptr}, bits, startSlice, flipXY, 0); });
        return r;
    }
    return readTiffParallelImageJAt(x, y, z, fileName, SliceOut{tiff, nullptr}, bits, startSlice, flipXY, 0);
}


// tiff pointer guaranteed to be NULL or the correct size array for the tiff file
// The slices zRange names (see readTiffParallelInfo) as [startSlice, startSlice + z); false, after printing why,
// when they are not slices of the file.
static bool sliceRange(const char* fileName, const TiffInfo &info, const std::vector<uint64_t> &zRange, uint64_t &startSlice, uint64_t &z)
{
	startSlice = 0;
	z = info.z;
    // One slice ({s}) or the slices [start, end). Slices past the end used to
    // reach the readers, which failed to find their directories and printed
    // that for each thread.
    if(zRange.size()){
        const uint64_t end = zRange.size() == 2 ? zRange[1] : zRange[0] + 1;
        if(zRange.size() > 2 || zRange[0] >= end || end > info.z){
            if(zRange.size() > 2) printf("Error: a slice range is one slice or [start, end), not %llu numbers\n", (unsigned long long)zRange.size());
            else printf("Error: slices [%llu, %llu) are not in \"%s\", which has %llu\n", (unsigned long long)zRange[0],
                        (unsigned long long)end, fileName, (unsigned long long)info.z);
            return false;
        }
        startSlice = zRange[0];
        z = end - zRange[0];
    }
	return true;
}

// The slices [startSlice, startSlice + z) of a file whose getTiffInfo is info, into out (see SliceOut) in the layout
// flipXY picks. Returns 1, after the reader has printed why, when the read fails.
static uint8_t readTiffParallelInfoAt(const char* fileName, const TiffInfo &info, const SliceOut &out, uint8_t flipXY,
                                      uint64_t startSlice, uint64_t z)
{
	const uint64_t x = info.x, y = info.y, bits = info.bits;
	// libtiff's own value, which is the TIFF default (2^32 - 1, one strip) when
	// the tag is missing; the readers limit it to the image height.
	const uint64_t stripSize = info.stripSize;
	const uint64_t samples = info.samples;   // 1=grayscale, 3=RGB, 4=RGBA (chunky or planar, both read channel-last)
	const bool tiled = info.tiled;
	const uint16_t compression = info.compression;
	// ImageJ images with ImageJ metadata: the ImageJ reader pulls the pixels off
	// disk as one contiguous block, which is not how tiled or planar data is
	// laid out, so those go through the normal readers instead.
	const uint8_t imageJIm = info.imageJ;

	// A stack of a few large slices with many strips each (two 4096 x 4096
	// planes, say) left most threads idle in the 3D reader, which gives each
	// slice one thread: LZW took 108 ms against 28 ms read slice by slice with
	// every thread. Each slice read that way has a fixed cost, since every
	// thread opens the file and walks to the slice, so this is only for large
	// slices (4 MB, or 16 MB uncompressed, where reading is only a copy) near
	// the start of the file.
	const uint64_t sliceStrips = (y + stripSize - 1) / std::max<uint64_t>(1, stripSize);
	const uint64_t sliceBytesAll = x*y*samples*(bits/8);
	const bool sliceBySlice = !imageJIm && !tiled && z > 1 && startSlice + z <= 64
	                          && sliceBytesAll >= (compression == COMPRESSION_NONE ? (uint64_t)16 << 20 : (uint64_t)4 << 20)
	                          && 2*z <= std::min<uint64_t>((uint64_t)omp_get_max_threads(), sliceStrips);
	const std::vector<uint64_t>* offsets = info.offsets.size() == info.directories ? &info.offsets : nullptr;
	uint8_t err = 0;
	if(imageJIm)    err = readTiffParallelImageJAt(x,y,z,fileName, out, bits, startSlice, flipXY, samples);
	else if(z <= 1) err = readTiffParallel2DAt(x,y,z,fileName, out.at(0, sliceBytesAll), bits, startSlice, stripSize, flipXY, offsets, samples, info.sampleFormat);
	else if(sliceBySlice){
		for(uint64_t s = 0; s < z && !err; s++)
			err = readTiffParallel2DAt(x,y,1,fileName, out.at(s, sliceBytesAll), bits, startSlice + s, stripSize, flipXY, offsets, samples, info.sampleFormat);
	}
	else            err = readTiffParallelAt(x,y,z,fileName, out, bits, startSlice, stripSize, flipXY, compression, offsets, samples, info.sampleFormat);
	return err;
}

// readTiffParallelInfoAt for the readers below: in a child made by fork(), on the thread that forked, the read
// runs on the child's thread for parallel regions (see forksafety.h), once for the whole read
static uint8_t readTiffParallelInfoRegions(const char* fileName, const TiffInfo &info, const SliceOut &out, uint8_t flipXY,
                                           uint64_t startSlice, uint64_t z)
{
	if(cpptiff_fork::needRegionThread()){
		uint8_t r = 1;
		cpptiff_fork::onRegionThread([&]{ r = readTiffParallelInfoAt(fileName, info, out, flipXY, startSlice, z); });
		return r;
	}
	return readTiffParallelInfoAt(fileName, info, out, flipXY, startSlice, z);
}

CPPTIFF_API void* readTiffParallelInfo(const char* fileName, const TiffInfo &info, void* tiff, uint8_t flipXY, const std::vector<uint64_t> &zRange)
{
	TIFFSetWarningHandler(DummyHandler);
	uint64_t startSlice, z;
	if(!sliceRange(fileName, info, zRange, startSlice, z)) return NULL;
	// Bytes are moved purely by bit width, so one allocation covers every
	// sample format.
	const uint64_t bits = info.bits;
	if(bits != 8 && bits != 16 && bits != 32 && bits != 64) return NULL;
	const bool allocated = !tiff;
	if(allocated){
		// (an ImageJ stack's images= count can be any number: its bytes, which cannot all be in a file when they do not
		// fit in 64 bits, made this size wrap, and bytes that fit in 64 bits but not in the file were allocated before
		// the reader found that, which failed without a word when they could not be, or took a mapping of that size.
		// The slices asked for must fit in the file, which one stat of it tells: the reader checks exactly where they
		// are, after this.)
		uint64_t bytes = 0, fileSize = 0;
		const bool fits = mulFits(info.x, info.y, bytes) && mulFits(bytes, z, bytes) && mulFits(bytes, info.samples, bytes) &&
		                  mulFits(bytes, bits/8, bytes);
		if(!fits || (info.imageJ && fileSizePath(fileName, fileSize) && bytes > fileSize)){
			if(info.imageJ) printf("File \"%s\" ends before its image data does\n", fileName);
			else printf("File \"%s\" is %llu x %llu x %llu pixels, more bytes than memory can hold\n", fileName,
			            (unsigned long long)info.x, (unsigned long long)info.y, (unsigned long long)z);
			return NULL;
		}
		tiff = malloc(bytes);
		if(!tiff){
			printf("File \"%s\" needs %llu bytes of memory for its pixels, which could not be allocated\n", fileName,
			       (unsigned long long)bytes);
			return NULL;
		}
	}
	// A failed read leaves part of the buffer unwritten, so report it instead of
	// returning partial data. The reader has already printed why.
	if(readTiffParallelInfoRegions(fileName, info, SliceOut{tiff, nullptr}, flipXY, startSlice, z)){
		if(allocated) free(tiff);
		return NULL;
	}
	return tiff;
}

CPPTIFF_API bool readTiffParallelInfo(const char* fileName, const TiffInfo &info, const std::vector<void*> &slices, uint8_t flipXY, const std::vector<uint64_t> &zRange)
{
	TIFFSetWarningHandler(DummyHandler);
	uint64_t startSlice, z;
	if(!sliceRange(fileName, info, zRange, startSlice, z)) return false;
	const uint64_t bits = info.bits;
	if(bits != 8 && bits != 16 && bits != 32 && bits != 64) return false;
	if(slices.size() != z){
		printf("Error: %llu destinations for the %llu slices read from \"%s\"\n", (unsigned long long)slices.size(),
		       (unsigned long long)z, fileName);
		return false;
	}
	// (the readers write whole samples through pointers of their size, which code vectorized for that size needs aligned)
	for(uint64_t k = 0; k < z; k++){
		if(!slices[k] || reinterpret_cast<uintptr_t>(slices[k]) % (bits/8)){
			printf("Error: slice %llu's destination is %s\n", (unsigned long long)(startSlice + k),
			       slices[k] ? "not aligned to its samples' size" : "NULL");
			return false;
		}
	}
	return !readTiffParallelInfoRegions(fileName, info, SliceOut{nullptr, slices.data()}, flipXY, startSlice, z);
}

CPPTIFF_API bool readTiffRefusal(const char* fileName, const TiffInfo &info, std::string &why, const std::vector<uint64_t> &zRange)
{
	why.clear();
	const uint64_t first = zRange.size() ? zRange[0] : 0;
	const uint64_t end = std::min<uint64_t>(info.directories, zRange.size() == 2 ? zRange[1] : zRange.size() ? first + 1 : info.directories);
	TiffPtr tif(openReaderTiff(fileName));
	if(!tif) return false;
	if(info.imageJ){
		const char* what = unreadable(tif.get(), info.sampleFormat, fileName);
		if(what) why = std::string("Directory 0 holds ") + what + ", which cpp-tiff does not read";
		return what != nullptr;
	}
	const std::vector<uint64_t>* offsets = info.offsets.size() == info.directories ? &info.offsets : nullptr;
	const DirPlan plan{info.x, info.y, info.bits, info.samples, 1, 0, 0, false, false, info.sampleFormat};
	for(uint64_t dir = first; dir < end; dir++){
		if(!setDirectoryWithRetry(tif.get(), dir, offsets)) why = "Directory " + std::to_string(dir) + " cannot be read";
		else if(compareDirectory(tif.get(), plan) == DirFit::none){
			char text[512];
			describeMisfit(text, sizeof text, tif.get(), dir, plan);
			why = text;
			while(!why.empty() && why.back() == '\n') why.pop_back();
		}
		if(!why.empty()) return true;
	}
	return false;
}

// One open and one walk of the directories for everything the read needs (it
// was three opens and a walk here).
CPPTIFF_API void* readTiffParallelWrapperHelper(const char* fileName, void* tiff, uint8_t flipXY, const std::vector<uint64_t> &zRange = {})
{
	TiffInfo info;
	const uint8_t bad = getTiffInfo(fileName, info);
	if(bad == 2 && zRange.empty()) printf("%s\n", tiffCutShort(fileName, info, "the slice range {0, " + std::to_string(info.z) + "}").c_str());
	if(bad == 1 || (bad && zRange.empty())) return NULL;
	return readTiffParallelInfo(fileName, info, tiff, flipXY, zRange);
}

CPPTIFF_API void* readTiffParallelWrapper(const char* fileName, const std::vector<uint64_t> &zRange)
{
	return readTiffParallelWrapperHelper(fileName,NULL,1,zRange);
}

CPPTIFF_API void* readTiffParallelWrapperNoXYFlip(const char* fileName, const std::vector<uint64_t> &zRange)
{
	return readTiffParallelWrapperHelper(fileName,NULL,0,zRange);
}

// (the pointer returned doesn't matter, as tiff is set in the function)
CPPTIFF_API void readTiffParallelWrapperSet(const char* fileName, void* tiff){
	readTiffParallelWrapperHelper(fileName,tiff,0);
}
