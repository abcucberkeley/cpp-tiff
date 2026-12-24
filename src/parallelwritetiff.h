#ifndef WRITETIFFPARALLEL_H
#define WRITETIFFPARALLEL_H

#include <cstdint>
#include <string>

// samples is the samples per pixel: 1 = grayscale, 3 = RGB, 4 = RGBA. Color
// data keeps each pixel's samples together: row-major (z, y, x, c), or MATLAB
// column-major (y, x, c, z) when transpose is true.
//
// mode: "w" writes a new file with every slice's directory first, before the
// image data (as GDAL writes cloud-optimized TIFFs), so that a reader finds them
// all at the start of the file instead of one after each slice's data (a walk
// of a stack's directories cold from network storage took a read for each);
// slices are linked into the file once their data is written, so that a write cut
// short holds only whole slices: those finished by then, of which up to the last
// 1 MB can be missing (64 MB in the classic layout). "wc" writes a new file
// of the classic layout, each slice's directory after its data (as cpp-tiff
// wrote "w" before). "a" adds slices to a file, of either layout, as "wc"
// writes them: the file may be another program's, classic TIFF or BigTIFF, and
// stays what it is (one that is empty or not there becomes a BigTIFF). Slices
// that cannot be added are refused (1 is returned and the reason printed), and
// the file stays as it was: samples of more than 8 bits to a file in the other byte
// order, slices to a classic file that would grow past 4 GB, to a stack with a
// directory for its first slice only (ImageJ's), or to a file that is cut
// short, damaged or no TIFF. The old slices are linked to the new ones last, so
// that an append that fails or is killed leaves the slices the file held.
// The new slices should have the file's size, type and samples per pixel:
// others are added as they are, but the readers then refuse to read the file as
// one stack. On macOS "w" writes the classic layout, as "wc" does, and "wf"
// writes the directories first (there, linking each slice made the write wait
// for the disk at its end).
uint8_t writeTiffSingle(const uint64_t x, const uint64_t y, const uint64_t z, const char* fileName, const void* tiff, const void* tiffOld, const uint64_t bits, const uint64_t startSlice, const uint64_t stripSize, const char* mode, const bool transpose, const std::string &compression, uint16_t sampleFormat = 0, uint64_t tileSize = 0, uint64_t samples = 1);

uint8_t writeTiffParallel(const uint64_t x, const uint64_t y, const uint64_t z, const char* fileName, const void* tiff, const void* tiffOld, const uint64_t bits, const uint64_t startSlice, const uint64_t stripSize, const char* mode, const bool transpose, const std::string &compression, uint16_t sampleFormat = 0, uint64_t tileSize = 0, uint64_t samples = 1);

// stripSize is rows per strip; 0 chooses them from the image size, as the
// Python and MATLAB writers do.
uint8_t writeTiffParallelWrapper(const uint64_t x, const uint64_t y, const uint64_t z, const char* fileName, const void* data, const uint64_t bits, const uint64_t startSlice, const uint64_t stripSize, const char* mode, const bool transpose, const std::string &compression, uint16_t sampleFormat = 0, uint64_t tileSize = 0, uint64_t samples = 1);

// The same, and why: what was printed when the file could not be written or added to (empty when it was, and for some
// failures: arguments that are refused, no memory).
uint8_t writeTiffParallelWrapper(const uint64_t x, const uint64_t y, const uint64_t z, const char* fileName, const void* data, const uint64_t bits, const uint64_t startSlice, const uint64_t stripSize, const char* mode, const bool transpose, const std::string &compression, uint16_t sampleFormat, uint64_t tileSize, uint64_t samples, std::string &why);

// Returns 0 on success.
uint8_t writeTiffParallelHelper(const char* fileName, const void* tiffOld, uint64_t bits, const char* mode, uint64_t x, uint64_t y, uint64_t z, uint64_t startSlice, const bool transpose, const std::string &compression, uint16_t sampleFormat = 0, uint64_t tileSize = 0, uint64_t samples = 1);

#endif
