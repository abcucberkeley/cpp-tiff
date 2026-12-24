#ifndef CPPTIFF_HELPERFUNCTIONS_H
#define CPPTIFF_HELPERFUNCTIONS_H
#include <cstdint>
#include <map>
#include <stdarg.h>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
// The path with a leading ~ or ~name expanded to that home folder; any other path unchanged
std::string expandTilde(const std::string &path);
#endif

void mkdirRecursive(const char *dir);

void DummyHandler(const char* module, const char* fmt, va_list ap);

uint8_t isImageJIm(const char* fileName);

uint64_t imageJImGetZ(const char* fileName);

// The number of directories; 0, after printing why, if the file cannot be opened as a TIFF or its list of directories
// breaks off (getTiffInfo's 2, which gives the number there is).
uint32_t getImageSizeZ(const char* fileName);

// {y, x, z} (malloc'd: free it), z the slices a read returns (TiffInfo::z: an
// ImageJ stack's slices); NULL if the file cannot be opened as a TIFF or its
// list of directories breaks off (getTiffInfo's 2, which gives the sizes). z is
// getTiffInfo's, what the readers read, a damaged images= count included, which
// is not held to the file's size here: the readers then refuse the read.
uint64_t* getImageSize(const char* fileName);

uint64_t getDataType(const char* fileName);

// Samples per pixel: 1 = grayscale, 3 = RGB, 4 = RGBA. Defaults to 1.
uint64_t getSamplesPerPixel(const char* fileName);

// Sample format: 1 = unsigned int, 2 = signed int, 3 = IEEE float. Defaults to 1.
uint64_t getSampleFormat(const char* fileName);

// What a read needs to know about a file, from one open and one walk of its
// directories (the functions above open the file once each).
struct TiffInfo {
    uint64_t x = 1, y = 1;
    // The directories, and the slices a read returns: the directories, or the
    // images= count of an ImageJ stack (one directory followed by every slice)
    uint64_t directories = 1, z = 1;
    uint64_t bits = 1, samples = 1;
    // 1 = unsigned int, 2 = signed int, 3 = IEEE float
    uint16_t sampleFormat = 1;
    // Rows per strip as libtiff reports it (2^32 - 1 when the tag is missing)
    uint64_t stripSize = 0;
    uint16_t compression = 1;
    bool planar = false, tiled = false;
    // Read through the ImageJ reader: an uncompressed, untiled, unplanar file
    // of one directory with an ImageJ description (isImageJIm)
    bool imageJ = false;
    // The ImageJ description's images= count (imageJImGetZ; 0 without one)
    uint64_t imageJImages = 0;
    // Where each directory starts in the file, as the walk found them: a read
    // given them (readTiffParallelInfo) reaches each of its slices' directories
    // with one read, where a new handle walked every directory before it. Empty
    // if the walk did not find them all; the readers then walk.
    std::vector<uint64_t> offsets;
};

// Fills info; returns 0, 1 if the file cannot be opened as a TIFF, or 2 if its
// list of directories breaks off, as in a file cut short (one whose last link
// leads elsewhere in the file is read as ever). info is filled then too:
// directories, those found, and z, the slices up to the last whose pixels are in
// the file (0: none). A read with a slice range within them works, and one
// without fails. It prints nothing: tiffCutShort gives the text.
uint8_t getTiffInfo(const char* fileName, TiffInfo &info);

// getTiffInfo for the files of one call, each looked at once however often the call names it. (By the name as it is
// given: a file named in two ways is looked at twice. A file that is replaced during the call fails, or is read as the
// new one.) Hidden: not exported from the library; .github/scripts/check_exports.sh
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif
class TiffInfos {
    std::map<std::string, std::pair<uint8_t, TiffInfo>> seen;
public:
    uint8_t get(const std::string &fileName, TiffInfo &info){
        const auto had = seen.find(fileName);
        if(had != seen.end()){ info = had->second.second; return had->second.first; }
        const uint8_t bad = getTiffInfo(fileName.c_str(), info);
        seen.emplace(fileName, std::make_pair(bad, info));
        return bad;
    }
};
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif

// What is wrong with a file whose getTiffInfo returned 2, how many slices can be
// read, and how: range is the argument that reads them, in the caller's words.
static inline std::string tiffCutShort(const std::string &fileName, const TiffInfo &info, const std::string &range = ""){
    // (1048576: libtiff takes no more directories)
    const std::string n = std::to_string(info.z);
    return "\"" + fileName + "\" " + (info.directories >= 1048576 ? "has more slices than can be read" : "is cut short or damaged")
           + (!info.z ? ": not even its first slice is whole."
                      : ": only its first " + (info.z == 1 ? "slice" : n + " slices") + " can be read.")
           + (range.empty() || !info.z ? "" : " Pass " + range + " to read " + (info.z == 1 ? "it." : "those."));
}

// The threads the calling thread's reads and writes use (OpenMP's setting for
// that thread: OMP_NUM_THREADS, or every CPU), and setting it for the calling
// thread only. (The library's own OpenMP runtime: bindings need not link one.)
int callThreads();
void setCallThreads(int n);

#endif
