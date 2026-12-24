#include "pathutil.h"
#include "apiexport.h"
#include <sys/stat.h>
#include <chrono>
#ifdef __linux__
#include <sys/resource.h>
#include <sys/vfs.h>
#endif

ThreadWaits threadWaits(){
    ThreadWaits w;
#ifdef __linux__
    struct rusage u;
    if(!getrusage(RUSAGE_THREAD, &u)){ w.sleeps = u.ru_nvcsw; w.blocks = u.ru_inblock; }
#endif
    return w;
}
bool inMemoryFolder(const char* path){
#ifdef __linux__
    struct statfs s;
    return !statfs(path, &s) && ((uint32_t)s.f_type == 0x01021994u || (uint32_t)s.f_type == 0x858458f6u);
#else
    (void)path;
    return false;
#endif
}
#ifdef __linux__
static thread_local OpenMeter* openMeter = nullptr;
OpenMeter::OpenMeter(const bool on, const bool counts) : counts(counts), was(openMeter){ if(on) openMeter = this; }
OpenMeter::~OpenMeter(){ openMeter = was; }
namespace {
// (one file opened, in the thread's meter where it has one)
struct Opening {
    OpenMeter* const m = openMeter;
    const long before = m && m->slow ? threadWaits().sleeps : m ? m->from : 0;
    const std::chrono::steady_clock::time_point from = m ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    ~Opening(){
        if(!m) return;
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
        m->seconds += took;
        if(!m->counts || took <= 50e-6) return;
        m->sleeps += threadWaits().sleeps - before;
        m->slow = true;
    }
};
}
#else
// (nothing is learnt from reads here, where a thread's waits are not counted, and MinGW's thread_local would be asked for at every open)
OpenMeter::OpenMeter(bool, const bool counts) : counts(counts), was(nullptr){}
OpenMeter::~OpenMeter(){}
namespace { struct Opening { Opening(){} }; }
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <string>

// The path in UTF-16: read as UTF-8, or in the ANSI code page when its bytes are not valid UTF-8 (empty
// when it cannot be read either way, or is empty)
static std::wstring widePath(const char* path){
    UINT codePage = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    int n = MultiByteToWideChar(codePage, flags, path, -1, NULL, 0);
    if(n <= 0){
        codePage = CP_ACP;
        flags = 0;
        n = MultiByteToWideChar(codePage, flags, path, -1, NULL, 0);
    }
    if(n <= 1) return std::wstring();
    std::wstring wide((size_t)n, L'\0');
    if(MultiByteToWideChar(codePage, flags, path, -1, &wide[0], n) <= 0) return std::wstring();
    wide.resize((size_t)n - 1);
    return wide;
}

TIFF* tiffOpenPathExt(const char* path, const char* mode, TIFFOpenOptions* options){
    const Opening opening;
    const std::wstring wide = widePath(path);
    return wide.empty() ? TIFFOpenExt(path, mode, options) : TIFFOpenWExt(wide.c_str(), mode, options);
}

CPPTIFF_API TIFF* tiffOpenPath(const char* path, const char* mode){
    return tiffOpenPathExt(path, mode, NULL);
}

CPPTIFF_API bool folderExistsPath(const char* path){
    const std::wstring wide = widePath(path);
    struct _stat64 info;
    return !wide.empty() && _wstat64(wide.c_str(), &info) == 0 && (info.st_mode & _S_IFDIR);
}

CPPTIFF_API int mkdirPath(const char* path){
    const std::wstring wide = widePath(path);
    return wide.empty() ? -1 : _wmkdir(wide.c_str());
}

bool fileSizePath(const char* path, uint64_t &size){
    const std::wstring wide = widePath(path);
    struct _stat64 info;
    if(wide.empty() || _wstat64(wide.c_str(), &info) != 0) return false;
    size = (uint64_t)info.st_size;
    return true;
}

int openPathUpdate(const char* path){
    return _wopen(widePath(path).c_str(), _O_RDWR | _O_BINARY | _O_NOINHERIT);
}
#else
TIFF* tiffOpenPathExt(const char* path, const char* mode, TIFFOpenOptions* options){
    const Opening opening;
    return TIFFOpenExt(path, mode, options);
}

#include <fcntl.h>
CPPTIFF_API TIFF* tiffOpenPath(const char* path, const char* mode){
    const Opening opening;
    return TIFFOpen(path, mode);
}

CPPTIFF_API bool folderExistsPath(const char* path){
    struct stat info;
    return stat(path, &info) == 0 && (info.st_mode & S_IFDIR);
}

CPPTIFF_API int mkdirPath(const char* path){
    return mkdir(path, 0777);
}

bool fileSizePath(const char* path, uint64_t &size){
    struct stat info;
    if(stat(path, &info) != 0) return false;
    size = (uint64_t)info.st_size;
    return true;
}

int openPathUpdate(const char* path){
    return open(path, O_RDWR | O_CLOEXEC);
}
#endif
