#ifndef CPPTIFF_STRIPDECODE_H
#define CPPTIFF_STRIPDECODE_H
#include <cstdint>
#include <vector>
#include "tiffio.h"

// (hidden: not exported from the library, as nothing of the GPU internals is; .github/scripts/check_exports.sh)
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif

// A strip's or a tile's decoded bytes, as TIFFReadEncodedStrip and TIFFReadEncodedTile give them (at most
// size of them; their count, or -1), LZW decoded by the library's own decoder where it can
// (parallelreadtiff.cpp). raw is the caller's buffer for the stored bytes, reused from one to the next.
// Internal to the library (not installed): the GPU reader decodes on the host with them what the GPU
// does not decode.
tmsize_t decodeStrip(TIFF* tif, uint32_t strip, void* buf, tmsize_t size, std::vector<uint8_t>& raw);
tmsize_t decodeTile(TIFF* tif, uint32_t tile, void* buf, tmsize_t size, std::vector<uint8_t>& raw);
// What the current directory holds that no reader reads right, for the error's text ("holds ..."), or nullptr: libtiff
// takes such directories, but gives other samples than the output's type and size promise. format: the first directory's
// SampleFormat, which the output is made from. Asked of each directory before anything of it is read. imageJ: the file's
// name where the ImageJ reader is to read it, which takes the bytes from the first strip on as they are.
const char* unreadable(TIFF* tif, uint16_t format, const char* imageJ = nullptr);
// Whether the ImageJ reader reads the current directory's image right: its strips back to back, its bits in the usual order
bool imageJStored(TIFF* tif, const char* fileName);
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif

#endif
