#include <cstdint>
#include <algorithm>
#include <cstring>
#include <sys/stat.h>
#include <string>
// For std::replace
#include <omp.h>
#include "tiffio.h"
#include "helperfunctions.h"
#include "pathutil.h"
#include "tiffdirs.h"
#include "stripdecode.h"
#include "apiexport.h"
#ifdef __linux__
#include <fcntl.h>
#endif
// Handle the tilde character in filenames on Linux/Mac
#ifndef _WIN32
#include <cerrno>
#include <vector>
#include <pwd.h>
#include <unistd.h>
// Expands a leading ~ to a home folder on Mac and Linux, as a shell and Python's os.path.expanduser
// do: ~ and ~/... to $HOME (when HOME is not set, the user's home folder from the user database),
// ~name and ~name/... to that user's home folder. The rest of the path is kept as it is, and a path
// that does not start with ~, or names a user who does not exist, is returned unchanged. (wordexp,
// used before, expanded the whole path as a shell word whenever it held a ~ anywhere: it cut the
// path at spaces, crashed on characters such as parentheses, and substituted variables and ran
// commands in $(...) and backquotes.)
CPPTIFF_API std::string expandTilde(const std::string &path){
    if(path.empty() || path[0] != '~') return path;
    const size_t end = std::min(path.find('/'), path.size());
    std::string home;
    const char* env = end == 1 ? getenv("HOME") : nullptr;
    if(env) home = env;
    else{
        const long hint = sysconf(_SC_GETPW_R_SIZE_MAX);
        std::vector<char> buf(hint > 0 ? (size_t)hint : 16384);
        struct passwd pw;
        struct passwd* found = nullptr;
        int err;
        while(true){
            err = end == 1 ? getpwuid_r(getuid(), &pw, buf.data(), buf.size(), &found)
                           : getpwnam_r(path.substr(1, end - 1).c_str(), &pw, buf.data(), buf.size(), &found);
            if(err != ERANGE || buf.size() >= (size_t(1) << 20)) break;
            buf.resize(buf.size() * 2);
        }
        if(err || !found || !found->pw_dir) return path;
        home = found->pw_dir;
    }
    while(!home.empty() && home.back() == '/') home.pop_back();
    const std::string out = home + path.substr(end);
    return out.empty() ? std::string("/") : out;
}
#endif

CPPTIFF_API bool folderExists(const std::string &folderName){
    return folderExistsPath(folderName.c_str());
}

// Recursively make a directory
CPPTIFF_API void mkdirRecursive(const char *dir) {
    if(folderExists(dir)) return;

    std::string dirPath(dir);
    if(!dirPath.size()) return;

    // Convert all \\ to / if on Windows
    #ifdef _WIN32
    std::replace(dirPath.begin(), dirPath.end(), '\\', '/');
    #endif

    // If there is a slash at the end, remove it
    if(dirPath.back() == '/') dirPath.pop_back();
    
    for(size_t i = 0; i < dirPath.size(); i++){
        if(dirPath[i] == '/'){
            dirPath[i] = '\0';

            mkdirPath(dirPath.c_str());

            dirPath[i] = '/';
        }
    }

    mkdirPath(dirPath.c_str());
}

CPPTIFF_API void DummyHandler(const char*, const char*, va_list)
{
    // ignore errors and warnings
}

// An error handler for one handle: sets *linkLost when the link from a directory
// to the next cannot be read, or leads back (see endsWith).
static int noteLostLink(TIFF*, void* linkLost, const char* module, const char*, va_list){
    if(module && !strcmp(module, "TIFFAdvanceDirectory")) *static_cast<bool*>(linkLost) = true;
    return 0;   // (the message goes on to the usual handler)
}

// Open a file for walking its directory chain. Counting directories touches a
// few bytes per IFD (entry count + next-IFD offset), and the IFDs of a stack
// are spread through the whole file, so the walk is one dependent disk read per
// IFD. With libtiff's default memory-mapped open each of those reads is a page
// fault that also pulls in the ~128 KB read-ahead window around the IFD; on a
// cold cache that made a 10,000-directory file take ~8 s to count (1.3 GB read
// for ~0.1 MB of IFDs). On Linux, opening without mmap ("rm") plus a random-
// access hint reads only the touched pages: ~1.6 s, ~40 MB. A warm walk takes
// longer this way, two reads and two seeks a directory: along 9,999 links
// 17-20 ms where one through the map took 4 (Skylake server CPUs), and 9 where
// it took 3 (Ice Lake). So a slice's read that is not told where its directory
// starts walks once for all its threads, by pread() (findDirectory). Windows
// and macOS measured slower without the map, so they keep the default mmap
// open. (Without the map also as a file may be cut meanwhile: openToRead.)
// linkLost (see noteLostLink) must outlive the handle. again: for the second
// look at a file (see tiffInfo), without the map on any system: it ends where
// the file did as it was made, which may have grown since.
static TIFF* openForDirectoryWalk(const char* fileName, bool &linkLost, bool again = false){
    linkLost = false;
    TIFFOpenOptions* options = TIFFOpenOptionsAlloc();
    if(options) TIFFOpenOptionsSetErrorHandlerExtR(options, noteLostLink, &linkLost);
#ifdef CPPTIFF_READS_WITHOUT_MAP
    (void)again;
    TIFF* tif = tiffOpenPathExt(fileName, "rm", options);
    if(options) TIFFOpenOptionsFree(options);
    if(!tif) return NULL;
  #ifdef POSIX_FADV_RANDOM
    posix_fadvise(TIFFFileno(tif), 0, 0, POSIX_FADV_RANDOM);
  #endif
    return tif;
#else
    TIFF* tif = tiffOpenPathExt(fileName, again ? "rm" : "r", options);
    if(options) TIFFOpenOptionsFree(options);
    return tif;
#endif
}

// The check for if it is an ImageJ image needs to be improved in the future
CPPTIFF_API uint8_t isImageJIm(const char* fileName){
    TIFF* tif = tiffOpenPath(fileName, openToRead);
    if(!tif) return 0;
    char* tiffDesc = NULL;
    if(TIFFGetField(tif, TIFFTAG_IMAGEDESCRIPTION, &tiffDesc)){
        if(strstr(tiffDesc, "ImageJ")){
            // The ImageJ fast layout is a single uncompressed IFD followed by
            // the raw slices. Read the compression from directory 0 first, then
            // probe for a second directory (one hop) instead of counting the
            // whole chain, which walked every IFD of a normal multi-page file.
            uint16_t compressed = 1;
            TIFFGetField(tif, TIFFTAG_COMPRESSION, &compressed);
            uint8_t multiDir = TIFFSetDirectory(tif,1) ? 1 : 0;
            TIFFClose(tif);
            if(multiDir || compressed != 1) return 0;
            else return 1;
        }
    }
    TIFFClose(tif);
    return 0;
}

CPPTIFF_API uint64_t imageJImGetZ(const char* fileName){
    TIFF* tif = tiffOpenPath(fileName, openToRead);
    if(!tif) return 0;
    char* tiffDesc = NULL;
    if(TIFFGetField(tif, TIFFTAG_IMAGEDESCRIPTION, &tiffDesc)){
        if(strstr(tiffDesc, "ImageJ")){
            char* nZ = strstr(tiffDesc,"images=");
            if(nZ){
                // Parse before TIFFClose: tiffDesc points into libtiff's
                // directory storage, which TIFFClose frees. Reading it after
                // the close only worked by allocator luck on Linux/Windows and
                // returned garbage on macOS.
                char* temp;
                // (strtoull: long is 32 bits on Windows, where strtol held a larger count to 2^31 - 1)
                uint64_t z = strtoull(nZ+7,&temp,10);
                TIFFClose(tif);
                return z;
            }
        }
    }
    TIFFClose(tif);
    return 0;
}

// The number of directories, found by stepping ahead 8x at a time and then
// bisecting; the handle starts on directory 0.
static uint32_t searchDirectories(TIFF* tif){
    uint32_t s = 0, m = 0, t = 1;
    while(TIFFSetDirectory(tif,t)){
        s = t;
        t *= 8;
        if(s > t){
            t = 4294967295;
            printf("Number of slices > 1073741824\n");
            break;
        }
    }
    while(s != t){
        m = (s+t+1)/2;
        if(TIFFSetDirectory(tif,m)){
            s = m;
        }
        else{
            if(m > 0) t = m-1;
            else t = m;
        }
    }
    return s+1;
}

// The number that n bytes of the file hold, in its byte order
static uint64_t numberOf(TIFF* tif, const uint8_t* b, int n){
    uint64_t value = 0;
    for(int i = 0; i < n; i++) value = value << 8 | b[TIFFIsBigEndian(tif) ? i : n - 1 - i];
    return value;
}

// The number of n bytes at a place in the file; false if it cannot be read
static bool numberAt(TIFF* tif, uint64_t at, int n, uint64_t &value){
    uint8_t b[8];
    const thandle_t h = TIFFClientdata(tif);
    if(TIFFGetSeekProc(tif)(h, at, SEEK_SET) != at || TIFFGetReadProc(tif)(h, b, n) != n) return false;
    value = numberOf(tif, b, n);
    return true;
}

// Whether the list of directories of a file, which does not end with the n-th (the handle's current one) as it should,
// breaks off there because the file is cut short or damaged:
// - that directory's link, or the entries or the link of the one it leads to, are not in the file;
// - it leads ahead to a directory of no entries, as where the space of a file was made before its bytes were written;
// - it leads to an image's directory (one with a width and a height) not read yet, which libtiff cannot read.
// A link to anything else in the file, such as an earlier directory or bytes that are no directory, is taken for an end:
// a stack that is whole but for its last link reads.
static bool breaksOff(TIFF* tif, uint32_t n){
    const uint64_t size = (uint64_t)TIFFGetSizeProc(tif)(TIFFClientdata(tif)), at = TIFFCurrentDirOffset(tif);
    const int countBytes = TIFFIsBigTIFF(tif) ? 8 : 2, entryBytes = TIFFIsBigTIFF(tif) ? 20 : 12, linkBytes = TIFFIsBigTIFF(tif) ? 8 : 4;
    uint64_t entries = 0, next = 0;
    // (a directory of no entries was read as another a moment ago: the file changes)
    if(!numberAt(tif, at, countBytes, entries) || !entries || !numberAt(tif, at + countBytes + entries*entryBytes, linkBytes, next)) return true;
    if(!next) return false;
    if(next >= size || !numberAt(tif, next, countBytes, entries)) return true;
    if(!entries) return next > at;
    // (libtiff takes no directory of more entries, and no more directories: the rest of such a stack cannot be read)
    if(entries > 4096) return false;
    if(countBytes + entries*entryBytes + linkBytes > size - next || n >= 1048576) return true;
    bool width = false, height = false;
    for(uint64_t i = 0; i < entries; i++){
        const uint64_t entry = next + countBytes + i*entryBytes;
        uint64_t tag = 0, type = 0, count = 0, value = 0;
        if(!numberAt(tif, entry, 2, tag)) return true;
        if(tag != TIFFTAG_IMAGEWIDTH && tag != TIFFTAG_IMAGELENGTH) continue;
        if(!numberAt(tif, entry + 2, 2, type) || !numberAt(tif, entry + 4, linkBytes, count)) return true;
        const int bytes = type == TIFF_SHORT ? 2 : type == TIFF_LONG ? 4 : type == TIFF_LONG8 && linkBytes == 8 ? 8 : 0;
        if(count != 1 || !bytes) continue;
        if(!numberAt(tif, entry + 4 + linkBytes, bytes, value)) return true;
        if(value && value <= INT32_MAX) (tag == TIFFTAG_IMAGEWIDTH ? width : height) = true;
    }
    // (by the number of the directory that the last link leads to, not by how many there are: a file that another program
    // cuts short meanwhile gives any smaller count, and the slices left then passed for the whole stack)
    tdir_t number = 0;
    return width && height && !(_TIFFGetDirNumberFromOffset(tif, next, &number) && number < n);
}

// Whether the link of the handle's current directory is in the file, and 0 (not one of a directory that has no entries now).
// Every count asks this, so in one read, as far as 512 bytes hold the directory (its link may be the file's last bytes).
static bool linkIsZero(TIFF* tif){
    const int countBytes = TIFFIsBigTIFF(tif) ? 8 : 2, entryBytes = TIFFIsBigTIFF(tif) ? 20 : 12, linkBytes = TIFFIsBigTIFF(tif) ? 8 : 4;
    const uint64_t at = TIFFCurrentDirOffset(tif);
    uint8_t b[512];
    const thandle_t h = TIFFClientdata(tif);
    if(TIFFGetSeekProc(tif)(h, at, SEEK_SET) != at) return false;
    const tmsize_t got = TIFFGetReadProc(tif)(h, b, sizeof b);
    const uint64_t entries = got < countBytes ? 0 : numberOf(tif, b, countBytes);
    uint64_t next = 0;
    if(!entries || entries > 65535) return false;   // (as many as libtiff takes)
    const tmsize_t link = countBytes + (tmsize_t)entries*entryBytes;
    if(link + linkBytes > (tmsize_t)sizeof b) return numberAt(tif, at + link, linkBytes, next) && !next;
    return got >= link + linkBytes && !numberOf(tif, b + link, linkBytes);
}

// Whether the list of directories ends with the n-th, whose link should be 0; the handle is left on that directory.
// (A step past the end leaves the handle on the last directory it read, one to a directory that cannot be read does not.
// libtiff takes a link it cannot read for a 0 when it reads the directory, but not when it steps past it, which the search
// did for the last one: linkLost, see noteLostLink. It may not have stepped past this one if a directory could not be read,
// or have met space made for the file but not written yet, which reads as zeros, without any error: so the link is read
// once more.)
static bool endsWith(TIFF* tif, uint32_t n, const bool &linkLost){
    return (TIFFCurrentDirectory(tif) == n - 1 || TIFFSetDirectory(tif, n - 1)) && TIFFLastDirectory(tif) && !linkLost && linkIsZero(tif);
}

// The number of directories of a list that did not end as it should with the n that a search found.
// cut: it breaks off after them (see breaksOff).
static uint32_t countOn(TIFF* tif, uint32_t n, bool &linkLost, bool &cut){
    cut = false;
    // (another program may be adding slices: on from the last directory as long as there are more. Then the last one is read
    // again, with its link: TIFFReadDirectory leaves the handle's place elsewhere when it fails, but not its number. A few
    // times without another: that program may link the next one between the step that finds the end and the look at the link)
    for(int none = 0; none < 3; none++){
        const uint32_t had = n;
        if(!TIFFSetDirectory(tif, n - 1)) break;
        while(n < 1048576 && TIFFReadDirectory(tif)) n++;   // (as many as libtiff takes)
        linkLost = false;
        if(TIFFSetDirectory(tif, n - 1) && endsWith(tif, n, linkLost)) return n;
        if(n > had) none = -1;
    }
    // (the search ends at a directory that cannot be read if it comes upon it, though its link may lead on: where one behind
    // it can be read, the list goes on to that one, and only a read of the damaged slice fails)
    for(uint32_t k = TIFFNumberOfDirectories(tif); k > n + 1; k--)
        if(TIFFSetDirectory(tif, k - 1)){ n = k; break; }
    cut = !TIFFSetDirectory(tif, n - 1) || breaksOff(tif, n);
    return n;
}

// Whether the file, of size bytes, holds every strip or tile of the current directory
static bool pixelsInFile(TIFF* tif, uint64_t size){
    const bool tiled = TIFFIsTiled(tif) != 0;
    uint32_t height = 0, rows = 0;
    uint16_t compression = COMPRESSION_NONE;
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &height);
    TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rows);
    TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &compression);
    rows = std::max<uint32_t>(1, std::min(rows, height));
    const uint32_t n = tiled ? TIFFNumberOfTiles(tif) : TIFFNumberOfStrips(tif), plane = (uint32_t)(((uint64_t)height + rows - 1)/rows);
    for(uint32_t s = 0; s < n; s++){
        const uint64_t at = TIFFGetStrileOffset(tif, s);
        uint64_t bytes = TIFFGetStrileByteCount(tif, s);
        // (an uncompressed one is read by its size, whatever larger byte count the file gives)
        if(compression == COMPRESSION_NONE)
            bytes = std::min<uint64_t>(bytes, tiled ? TIFFTileSize64(tif) : TIFFVStripSize64(tif, std::min(rows, height - (plane ? s % plane : 0)*rows)));
        if(at > size || bytes > size - at) return false;
    }
    return true;
}

// getTiffInfo's look at a file: the first, which gives lookAgain where the list of directories does not end as it should, or
// the second (again), whose answer counts. The file is opened anew for that one: a read that failed only once, as on network
// storage, is no damage, and a file that another program writes may be whole, or longer, by now.
static const uint8_t lookAgain = 3;
static uint8_t tiffInfo(const char* fileName, TiffInfo &info, const bool again){
    TIFFSetWarningHandler(DummyHandler);
    bool linkLost, cut = false;
    TIFF* tif = openForDirectoryWalk(fileName, linkLost, again);
    if(!tif) return 1;
    info = TiffInfo();
    uint32_t x = 1, y = 1, rowsPerStrip = 0;
    uint16_t bits = 1, spp = 1, planarConfig = PLANARCONFIG_CONTIG, sampleFormat = SAMPLEFORMAT_UINT, compression = COMPRESSION_NONE;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &x);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &y);
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rowsPerStrip);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planarConfig);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sampleFormat);
    TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &compression);
    info.x = x; info.y = y; info.bits = bits; info.samples = spp;
    info.sampleFormat = sampleFormat; info.stripSize = rowsPerStrip; info.compression = compression;
    info.planar = spp > 1 && planarConfig == PLANARCONFIG_SEPARATE;
    info.tiled = TIFFIsTiled(tif);
    // The description belongs to directory 0, which the walk below frees, so
    // it is parsed first.
    bool imageJDescription = false;
    char* desc = NULL;
    if(TIFFGetField(tif, TIFFTAG_IMAGEDESCRIPTION, &desc) && desc && strstr(desc, "ImageJ")){
        imageJDescription = true;
        const char* images = strstr(desc, "images=");
        if(images){
            char* end;
            // (64 bits on every platform: long, which strtol returns, is 32 bits on Windows, where a count past
            // 2^31 - 1 was held to it, so that a crafted count read differently there)
            info.imageJImages = strtoull(images+7, &end, 10);
        }
        // (one image that the ImageJ reader would read wrong, such as one whose strips a program that kept the
        // description stored apart, is the other readers'; of a stack of several only the first has strips: refused)
        if(info.imageJImages <= 1 && compression == COMPRESSION_NONE && !info.tiled && !info.planar) imageJDescription = imageJStored(tif, fileName);
    }
    uint32_t n = searchDirectories(tif);
    if(!endsWith(tif, n, linkLost)){
        if(!again){ TIFFClose(tif); return lookAgain; }
        n = countOn(tif, n, linkLost, cut);
    }
    info.directories = n;
    // The walk went through every directory, so the handle's map has them all
    info.offsets.resize(info.directories);
    for(uint64_t d = 0; d < info.directories; d++)
        if(!_TIFFGetOffsetFromDirNumber(tif, (tdir_t)d, &info.offsets[d])){
            info.offsets.clear();
            break;
        }
    // (of a list that breaks off, the slices up to the last whole one: a file is often cut within the pixels of the last
    // directory it holds)
    info.z = info.directories;
    if(cut){
        const uint64_t size = (uint64_t)TIFFGetSizeProc(tif)(TIFFClientdata(tif));
        while(info.z && !(TIFFSetDirectory(tif, (tdir_t)(info.z - 1)) && pixelsInFile(tif, size))) info.z--;
    }
    TIFFClose(tif);
    info.imageJ = imageJDescription && info.directories == 1 && compression == COMPRESSION_NONE && !info.tiled && !info.planar;
    // (an ImageJ stack's slices are not counted by its directories, and whether they are all there the reader checks)
    if(info.imageJ && info.imageJImages > 1){ info.z = info.imageJImages; return 0; }
    return cut ? 2 : 0;
}

CPPTIFF_API uint8_t getTiffInfo(const char* fileName, TiffInfo &info){
    const uint8_t bad = tiffInfo(fileName, info, false);
    return bad == lookAgain ? tiffInfo(fileName, info, true) : bad;
}

CPPTIFF_API uint32_t getImageSizeZ(const char* fileName){
    TIFFSetWarningHandler(DummyHandler);
    bool linkLost;
    TIFF* tif = openForDirectoryWalk(fileName, linkLost);
    if(!tif){ printf("File \"%s\" cannot be opened\n",fileName); return 0; }
    const uint32_t z = searchDirectories(tif);
    const bool whole = endsWith(tif, z, linkLost);
    TIFFClose(tif);
    if(whole) return z;
    TiffInfo info;
    const uint8_t bad = tiffInfo(fileName, info, true);
    if(bad == 2) printf("%s\n", tiffCutShort(fileName, info).c_str());
    else if(bad) printf("File \"%s\" cannot be opened\n",fileName);
    return bad ? 0 : (uint32_t)info.directories;
}

CPPTIFF_API int callThreads(){
    return omp_get_max_threads();
}

CPPTIFF_API void setCallThreads(int n){
    if(n > 0) omp_set_num_threads(n);
}

// {y, x, z}, z the slices the readers read (getTiffInfo's z: an ImageJ stack's
// images= count, which it counted as its one directory, so that a caller
// sizing a volume by it read or wrote one slice of such a stack)
CPPTIFF_API uint64_t* getImageSize(const char* fileName){
    TiffInfo info;
    const uint8_t bad = getTiffInfo(fileName, info);
    if(bad == 2){ printf("%s\n", tiffCutShort(fileName, info).c_str()); return NULL; }
    if(bad){ printf("File \"%s\" cannot be opened\n",fileName); return NULL; }

    uint64_t* dims = (uint64_t*)malloc(3*sizeof(uint64_t));
    if(!dims) return NULL;
    dims[0] = info.y;
    dims[1] = info.x;
    dims[2] = info.z;
    return dims;
}

// Returns number of bits the tiff file is.
CPPTIFF_API uint64_t getDataType(const char* fileName){
    TIFFSetWarningHandler(DummyHandler);
    TIFF* tif = tiffOpenPath(fileName, openToRead);
    if(!tif){ printf("File \"%s\" cannot be opened\n",fileName); return 0; }

    uint64_t bits = 1;
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFClose(tif);

    return bits;
}

// Returns the samples per pixel (1 = grayscale, 3 = RGB, 4 = RGBA).
// Uses the defaulted getter so files that omit the tag report 1.
CPPTIFF_API uint64_t getSamplesPerPixel(const char* fileName){
    TIFFSetWarningHandler(DummyHandler);
    TIFF* tif = tiffOpenPath(fileName, openToRead);
    if(!tif){ printf("File \"%s\" cannot be opened",fileName); return 1; }

    uint16_t spp = 1;
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFClose(tif);

    return spp;
}

// Returns the sample format (1 = unsigned int, 2 = signed int, 3 = IEEE float).
// Uses the defaulted getter so files that omit the tag report unsigned int.
CPPTIFF_API uint64_t getSampleFormat(const char* fileName){
    TIFFSetWarningHandler(DummyHandler);
    TIFF* tif = tiffOpenPath(fileName, openToRead);
    if(!tif){ printf("File \"%s\" cannot be opened",fileName); return 1; }

    uint16_t sf = SAMPLEFORMAT_UINT;
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sf);
    TIFFClose(tif);

    return sf;
}

