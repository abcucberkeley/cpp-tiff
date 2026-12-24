#ifndef READTIFFPARALLEL_H
#define READTIFFPARALLEL_H

#include <cstdint>
#include <string>
#include <vector>

// compression is the file's TIFF compression, or 0 if the caller does not know it.
uint8_t readTiffParallel(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint64_t stripSize, uint8_t flipXY, uint16_t compression = 0);

uint8_t readTiffParallel2D(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint64_t stripSize, uint8_t flipXY);

uint8_t readTiffParallelImageJ(uint64_t x, uint64_t y, uint64_t z, const char* fileName, void* tiff, uint64_t bits, uint64_t startSlice, uint64_t stripSize, uint8_t flipXY);

struct TiffInfo;

// Reads slices of a file whose getTiffInfo is info (all of them, or zRange:
// {first} or {first, end}) into tiff, or into a new buffer when tiff is NULL,
// row-major (z, y, x[, c]) when flipXY is 0. Returns the buffer, or NULL if
// the read fails.
void* readTiffParallelInfo(const char* fileName, const TiffInfo &info, void* tiff, uint8_t flipXY, const std::vector<uint64_t> &zRange = {});

// Reads the same slices into one destination per slice: slices[k] gets slice k
// of the read (the range's first is slice 0), x*y*samples*(bits/8) bytes in the
// layout flipXY picks, (y, x[, c]) column-major with flipXY or (y, x[, c])
// row-major without, aligned to its samples' size. There must be one for each
// slice read. Returns true when every slice was read; false, after printing
// why, when not (a slice may then be partly written).
bool readTiffParallelInfo(const char* fileName, const TiffInfo &info, const std::vector<void*> &slices, uint8_t flipXY, const std::vector<uint64_t> &zRange = {});

// Why a read of those slices that failed cannot work, for an error's text: the first directory of them that cannot be
// read, does not fit the first one's size and type, or holds what cpp-tiff does not read ("Directory 3 holds ...";
// directories count from 0), into why; false, and why empty, when none is such a directory. Looks at the directories,
// not at the pixels.
bool readTiffRefusal(const char* fileName, const TiffInfo &info, std::string &why, const std::vector<uint64_t> &zRange = {});

// One call for getTiffInfo and readTiffParallelInfo, in MATLAB's layout and (NoXYFlip) row-major. NULL, after printing
// why, if the read fails; so too, without zRange, for a file whose list of directories breaks off (getTiffInfo's 2).
void* readTiffParallelWrapper(const char* fileName, const std::vector<uint64_t> &zRange = {});

void* readTiffParallelWrapperNoXYFlip(const char* fileName, const std::vector<uint64_t> &zRange = {});

void readTiffParallelWrapperSet(const char* fileName, void* tiff);

#endif
