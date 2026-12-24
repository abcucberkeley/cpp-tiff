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

CPPTIFF_API void DummyHandler(const char* module, const char* fmt, va_list ap)
{
    // ignore errors and warnings
}

// Open a file for walking its directory chain. Counting directories touches a
// few bytes per IFD (entry count + next-IFD offset), and the IFDs of a stack
// are spread through the whole file, so the walk is one dependent disk read per
// IFD. With libtiff's default memory-mapped open each of those reads is a page
// fault that also pulls in the ~128 KB read-ahead window around the IFD; on a
// cold cache that made a 10,000-directory file take ~8 s to count (1.3 GB read
// for ~0.1 MB of IFDs). On Linux, opening without mmap ("rm") plus a random-
// access hint reads only the touched pages: ~1.6 s, ~40 MB, warm walks
// unchanged. Windows and macOS measured slower this way (the extra read() per
// hop costs more than the mapped fault path there), so they keep the default
// mmap open. Only the count uses this; the readers keep their mmap handles.
static TIFF* openForDirectoryWalk(const char* fileName){
#ifdef __linux__
    TIFF* tif = tiffOpenPath(fileName, "rm");
    if(!tif) return NULL;
  #ifdef POSIX_FADV_RANDOM
    posix_fadvise(TIFFFileno(tif), 0, 0, POSIX_FADV_RANDOM);
  #endif
    return tif;
#else
    return tiffOpenPath(fileName, "r");
#endif
}

// The check for if it is an ImageJ image needs to be improved in the future
CPPTIFF_API uint8_t isImageJIm(const char* fileName){
    TIFF* tif = tiffOpenPath(fileName, "r");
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
    TIFF* tif = tiffOpenPath(fileName, "r");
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
static uint32_t countDirectories(TIFF* tif){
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

CPPTIFF_API uint32_t getImageSizeZ(const char* fileName){
    TIFFSetWarningHandler(DummyHandler);
    TIFF* tif = openForDirectoryWalk(fileName);
    if(!tif){ printf("File \"%s\" cannot be opened\n",fileName); return 0; }
    const uint32_t z = countDirectories(tif);
    TIFFClose(tif);
    return z;
}

CPPTIFF_API uint8_t getTiffInfo(const char* fileName, TiffInfo &info){
    TIFFSetWarningHandler(DummyHandler);
    TIFF* tif = openForDirectoryWalk(fileName);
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
    info.directories = countDirectories(tif);
    // The walk went through every directory, so the handle's map has them all
    info.offsets.resize(info.directories);
    for(uint64_t d = 0; d < info.directories; d++)
        if(!_TIFFGetOffsetFromDirNumber(tif, (tdir_t)d, &info.offsets[d])){
            info.offsets.clear();
            break;
        }
    TIFFClose(tif);
    info.z = info.directories;
    info.imageJ = imageJDescription && info.directories == 1 && compression == COMPRESSION_NONE && !info.tiled && !info.planar;
    if(info.imageJ && info.imageJImages) info.z = info.imageJImages;
    return 0;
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
    if(getTiffInfo(fileName, info)){ printf("File \"%s\" cannot be opened\n",fileName); return NULL; }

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
    TIFF* tif = tiffOpenPath(fileName, "r");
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
    TIFF* tif = tiffOpenPath(fileName, "r");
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
    TIFF* tif = tiffOpenPath(fileName, "r");
    if(!tif){ printf("File \"%s\" cannot be opened",fileName); return 1; }

    uint16_t sf = SAMPLEFORMAT_UINT;
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sf);
    TIFFClose(tif);

    return sf;
}

