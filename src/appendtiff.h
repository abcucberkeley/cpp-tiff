#ifndef CPPTIFF_APPENDTIFF_H
#define CPPTIFF_APPENDTIFF_H
#include <cstdint>
#include <string>
#include <vector>
#include "tiffio.h"

// Appending slices to a file that is there (mode "a"). (hidden: not exported from the library;
// .github/scripts/check_exports.sh)
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif

// A file libtiff writes through functions of our own
class RawFile {
public:
    virtual ~RawFile(){}
    virtual tmsize_t read(void* data, tmsize_t size) = 0;
    virtual tmsize_t write(const void* data, tmsize_t size) = 0;
    virtual toff_t seek(toff_t off, int whence) = 0;
    virtual toff_t size() const = 0;
    // Everything written so far handed to the system
    virtual bool flush() = 0;
    // What was written after byte n dropped, waiting or in the file
    virtual bool cut(uint64_t n) = 0;
    // 0 when every write, and the close itself, went well
    virtual int close() = 0;
};

// A file opened for reading and writing that must be there, each read and write one call of the system's
class PlainFile final : public RawFile {
public:
    ~PlainFile(){ close(); }
    bool open(const char* path);
    tmsize_t read(void* data, tmsize_t size) override;
    tmsize_t write(const void* data, tmsize_t size) override;
    toff_t seek(toff_t off, int whence) override;
    toff_t size() const override;
    bool flush() override { return !failed_; }
    bool cut(uint64_t n) override;
    int close() override;
private:
    int fd_ = -1;
    bool failed_ = false;
};

// The file of an append, between libtiff and file: libtiff adds the slices as it finds the file, classic or BigTIFF,
// and the one place of the old file that changes, the link from its last directory (or its header) to the first new
// one, is written last, by commit(), once all else is in the file. So an append that fails, or is killed, leaves the
// slices the file held, and abandon() gives back the file as it was. libtiff finds the last directory in one step: it
// is given its place for the first one's, which check() has already walked from.
class AppendFile {
public:
    explicit AppendFile(RawFile& file) : file_(file) {}
    // Whether slices of samples of sampleBytes bytes can be added to the file; false with why, nothing written.
    // rawBytes: the data's bytes in the file, or 0 when they are not known yet (compressed): a classic file that would
    // then grow past 4 GB fails at the write that would, and abandon() gives back the old one.
    bool check(uint64_t slices, uint64_t sampleBytes, uint64_t rawBytes, std::string& why);
    // The file as TIFFClientOpen opens it
    TIFF* open(const char* name);
    // The new slices linked to the old ones; false if anything could not be written
    bool commit();
    // Nothing more written, and what was written dropped: the file as it was
    void abandon();
    // The same after a close that failed (network storage can report a full disk only there), on the file at path
    // (false if it could not be put back)
    bool undo(const char* path) const;
    // Whether a write of `bytes` more failed since the file would have grown past what a classic TIFF holds
    bool tooBig(uint64_t bytes) const;
    static const char* tooBigText();

    tmsize_t read(void* data, tmsize_t size);
    tmsize_t write(const void* data, tmsize_t size);
    toff_t seek(toff_t off, int whence);
    toff_t size() const { return file_.size(); }
    int close(){ return file_.close(); }
private:
    // The last bytes read, and more after them the more they are read in order
    struct Window { std::vector<uint8_t> buf; uint64_t at = 0, bytes = 0, step = 512; };
    const uint8_t* get(Window& w, uint64_t off, uint64_t n, uint64_t ahead = 0);
    uint64_t number(const uint8_t* p, int bytes) const;
    struct Array { uint64_t type = 0, n = 0, at = 0; int bytes = 0; };
    bool array(const Array& a, Window& w, uint64_t from, uint64_t n, uint64_t* out);
    struct First;
    bool directory(uint64_t off, bool main, bool whole, uint64_t& next, uint64_t& linkAt, First* first, std::string& why);
    void overlay(void* data, uint64_t off, uint64_t n, uint64_t at, const uint8_t* patch) const;

    RawFile& file_;
    bool big_ = false, swab_ = false, held_ = false, dead_ = false, tooBig_ = false;
    int linkBytes_ = 4;
    uint64_t pos_ = 0, old_ = 0;         // (old_: the file's bytes before the append)
    uint64_t dirs_ = 0, linkAt_ = 0;     // the old directories, and where the link to the first new one goes
    uint64_t end_ = 0;                   // the end of what belongs to the directories checked whole
    uint64_t change_ = UINT64_MAX;       // the last directory's link, once it is reached
    bool suspect_ = false;               // a strip or tile that seems to end past the file
    uint8_t last_[8] = {0}, link_[8] = {0};   // where the last old directory is, and that link, as in the file
    Window dirWindow_, offsetWindow_, countWindow_;
};

#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif

#endif
