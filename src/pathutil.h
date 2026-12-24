#ifndef CPPTIFF_PATHUTIL_H
#define CPPTIFF_PATHUTIL_H
#include <cstdint>
#include <cstdio>
#include "tiffio.h"

// Opening files by their path, inside the library. Paths are UTF-8 on every platform. On Windows they are
// opened with Windows' wide-character functions, so that names in any script open: its narrow functions read
// a path's bytes in the ANSI code page, so that a folder named "café" or "日本" could not be opened from
// Python, Java or C++, which pass UTF-8. A path whose bytes are not valid UTF-8 is read in the ANSI code
// page, as callers that passed such paths before had them read (MATLAB's mxArrayToString, a narrow argv).
TIFF* tiffOpenPath(const char* path, const char* mode);
// The mode to open a file with that is only read. On Linux "rm", without libtiff's memory map: a file that another program
// writes again in place, cut to 0 bytes first, ends a process that touches its map behind the new end (SIGBUS), where read()
// comes back short and libtiff makes an error of it. macOS sends that signal too, but keeps the map: without it stacks of
// 10,000 small images and of planar 256 x 256 images took 1.3 times as long with 1 thread and 2-3 times with 10 (M2 Pro).
// Windows refuses to cut a local file that is mapped: the writer's truncation fails (ERROR_USER_MAPPED_FILE) for as long
// as a call has the file open. (Whether the server of a network share refuses it too is not known.)
#if defined(__linux__)
#define CPPTIFF_READS_WITHOUT_MAP
static const char* const openToRead = "rm";
#else
static const char* const openToRead = "r";
#endif
bool folderExistsPath(const char* path);
int mkdirPath(const char* path);

// (hidden: not exported from the library; .github/scripts/check_exports.sh)
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif
// The size of the file at path in bytes, from one stat of it; false when it cannot be found
bool fileSizePath(const char* path, uint64_t &size);
// tiffOpenPath with libtiff's options for the handle (NULL: none)
TIFF* tiffOpenPathExt(const char* path, const char* mode, TIFFOpenOptions* options);
// The file at path, which must be there, opened to read and write it (binary, not inherited by programs started); -1
// with errno when it cannot be
int openPathUpdate(const char* path);
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif

#endif
