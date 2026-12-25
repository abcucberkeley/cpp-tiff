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
#if defined(__linux__) && !defined(CPPTIFF_TEST_WITH_MAP)   // (that one: tests/growing.cpp)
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
// What the system has counted for the calling thread so far (Linux): how often it gave up its CPU to wait (-1 where that is not counted), and
// the blocks it had read in from storage (0 for a file in memory; not every kernel counts those of every file system)
struct ThreadWaits { long sleeps = -1, blocks = 0; };
ThreadWaits threadWaits();
// Whether the file lies in a memory folder (tmpfs, as /dev/shm, or ramfs; Linux)
bool inMemoryFolder(const char* path);
// (Linux; elsewhere it stays at 0) While one lives, what opening files with the functions above takes on the thread that made it: the time, and if it counts the waits in it (a network
// server is asked each time, also for a file in memory). One at a time on a thread
struct OpenMeter {
    double seconds = 0;
    long sleeps = 0;
    // (the waits too, by system calls, but only of files that took over 50 us, as one that waits for a server does: from holds the thread's before the
    // first of them, whose own are then all since, and slow says that there was one)
    const bool counts;
    long from = 0;
    bool slow = false;
    explicit OpenMeter(bool on, bool counts);
    ~OpenMeter();
    OpenMeter(const OpenMeter&) = delete;
    OpenMeter& operator=(const OpenMeter&) = delete;
private:
    OpenMeter* was;
};
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif

#endif
