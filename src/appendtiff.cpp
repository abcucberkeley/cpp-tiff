#include "appendtiff.h"
#include "pathutil.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#define CPPTIFF_READ _read
#define CPPTIFF_WRITE _write
#define CPPTIFF_CLOSE _close
#define CPPTIFF_SEEK _lseeki64
#define CPPTIFF_CUT _chsize_s
#else
#include <unistd.h>
#include <sys/stat.h>
#define CPPTIFF_READ ::read
#define CPPTIFF_WRITE ::write
#define CPPTIFF_CLOSE ::close
#define CPPTIFF_SEEK lseek
#define CPPTIFF_CUT ftruncate
#endif

// ---- PlainFile

bool PlainFile::open(const char* path){
    close();
    failed_ = false;
    fd_ = openPathUpdate(path);
    return fd_ >= 0;
}

tmsize_t PlainFile::read(void* data, tmsize_t size){
    tmsize_t got = 0;
    while(got < size){
        const auto k = CPPTIFF_READ(fd_, static_cast<uint8_t*>(data) + got, (unsigned)std::min<tmsize_t>(size - got, (tmsize_t)1 << 30));
        if(k < 0 && errno == EINTR) continue;
        if(k <= 0) break;
        got += (tmsize_t)k;
    }
    return got;
}

tmsize_t PlainFile::write(const void* data, tmsize_t size){
    tmsize_t put = 0;
    while(put < size){
        const auto k = CPPTIFF_WRITE(fd_, static_cast<const uint8_t*>(data) + put, (unsigned)std::min<tmsize_t>(size - put, (tmsize_t)1 << 30));
        if(k < 0 && errno == EINTR) continue;
        if(k <= 0){ failed_ = true; return -1; }
        put += (tmsize_t)k;
    }
    return put;
}

toff_t PlainFile::seek(toff_t off, int whence){ return (toff_t)CPPTIFF_SEEK(fd_, (int64_t)off, whence); }

toff_t PlainFile::size() const {
#ifdef _WIN32
    struct _stat64 st;
    return fd_ >= 0 && _fstat64(fd_, &st) == 0 ? (toff_t)st.st_size : 0;
#else
    struct stat st;
    return fd_ >= 0 && fstat(fd_, &st) == 0 ? (toff_t)st.st_size : 0;
#endif
}

bool PlainFile::cut(uint64_t n){ return fd_ >= 0 && CPPTIFF_CUT(fd_, (int64_t)n) == 0; }

int PlainFile::close(){
    const int r = fd_ >= 0 ? CPPTIFF_CLOSE(fd_) : 0;
    fd_ = -1;
    if(r != 0) failed_ = true;
    return failed_ ? -1 : 0;
}

// ---- AppendFile

// The bytes a classic TIFF's 32-bit offsets reach
static const uint64_t kClassicMax = 0xFFFFFFFFull;
// The directories of one file that libtiff reads (its TIFF_MAX_DIR_COUNT)
static const uint64_t kMaxDirectories = 1048576;
// The bytes of padding a writer may leave at the end of a file
static const uint64_t kPadding = 8;

const char* AppendFile::tooBigText(){
    return "it is a classic TIFF, which holds at most 4 GB, and would grow past that (read it and write it with mode \"w\", which makes a BigTIFF)";
}

// (libtiff refuses such a write itself where it can tell)
bool AppendFile::tooBig(uint64_t bytes) const {
    return tooBig_ || (!big_ && (uint64_t)file_.size() + bytes > kClassicMax);
}

// n bytes of the file at off, or NULL if they are not all in it. ahead: the bytes from off on that are wanted next
const uint8_t* AppendFile::get(Window& w, uint64_t off, uint64_t n, uint64_t ahead){
    if(off > old_ || n > old_ - off) return NULL;
    // (an entry's own value, and arrays right after their directory, are in the directory's window already)
    if(off >= dirWindow_.at && off + n <= dirWindow_.at + dirWindow_.bytes) return &dirWindow_.buf[(size_t)(off - dirWindow_.at)];
    if(off < w.at || off + n > w.at + w.bytes){
        // (a file's directories lie together, as mode "w" writes them, or each after its slice's data, where reading more
        // than the directory took longer)
        w.step = w.bytes && off >= w.at && off <= w.at + 2*w.bytes ? std::min<uint64_t>(2*w.step, (uint64_t)64 << 10) : 512;
        const uint64_t want = std::min(std::max(n, std::max(w.step, std::min(ahead, (uint64_t)64 << 10))), old_ - off);
        w.buf.resize((size_t)want);
        w.at = off;
        w.bytes = 0;
        file_.seek((toff_t)off, SEEK_SET);
        const tmsize_t k = file_.read(w.buf.data(), (tmsize_t)want);
        w.bytes = k > 0 ? (uint64_t)k : 0;
        if(w.bytes < n) return NULL;
    }
    return &w.buf[(size_t)(off - w.at)];
}

// A number of the file's, in its byte order
uint64_t AppendFile::number(const uint8_t* p, int bytes) const {
    uint16_t a; uint32_t b; uint64_t c;
    switch(bytes){
        case 1: return *p;
        case 2: memcpy(&a, p, 2); if(swab_) TIFFSwabShort(&a); return a;
        case 4: memcpy(&b, p, 4); if(swab_) TIFFSwabLong(&b); return b;
        default: memcpy(&c, p, 8); if(swab_) TIFFSwabLong8(&c); return c;
    }
}

// Values [from, from + n) of an entry of whole numbers
bool AppendFile::array(const Array& a, Window& w, uint64_t from, uint64_t n, uint64_t* out){
    const uint8_t* p = get(w, a.at + from*a.bytes, n*a.bytes, (a.n - from)*a.bytes);
    if(!p) return false;
    // (a file with a strip a row has thousands a slice)
    if(!swab_ && a.bytes == 8) memcpy(out, p, (size_t)n*8);
    else if(!swab_ && a.bytes == 4) for(uint64_t i = 0; i < n; i++){ uint32_t v; memcpy(&v, p + i*4, 4); out[i] = v; }
    else for(uint64_t i = 0; i < n; i++) out[i] = number(p + i*a.bytes, a.bytes);
    return true;
}

// What the first directory says of slices that have no directory of their own
struct AppendFile::First {
    uint64_t compression = 1, samples = 1, planar = 1;
    bool tiled = false;
    std::string description;
};

// The entries of a directory that check() uses, those with one number first
enum { kWide, kHigh, kBits, kCompression, kPhotometric, kSamples, kRowsPerStrip, kPlanar, kTileWide, kTileHigh, kSubsampling, kNumbers,
       kStripOffsets = kNumbers, kTileOffsets, kStripCounts, kTileCounts, kSubIFD, kDescription, kOther };
static int entryKind(uint64_t tag){
    switch(tag){
        case TIFFTAG_IMAGEWIDTH: return kWide;               case TIFFTAG_IMAGELENGTH: return kHigh;
        case TIFFTAG_BITSPERSAMPLE: return kBits;            case TIFFTAG_COMPRESSION: return kCompression;
        case TIFFTAG_PHOTOMETRIC: return kPhotometric;       case TIFFTAG_SAMPLESPERPIXEL: return kSamples;
        case TIFFTAG_ROWSPERSTRIP: return kRowsPerStrip;     case TIFFTAG_PLANARCONFIG: return kPlanar;
        case TIFFTAG_TILEWIDTH: return kTileWide;            case TIFFTAG_TILELENGTH: return kTileHigh;
        case TIFFTAG_YCBCRSUBSAMPLING: return kSubsampling;  case TIFFTAG_STRIPOFFSETS: return kStripOffsets;
        case TIFFTAG_TILEOFFSETS: return kTileOffsets;       case TIFFTAG_STRIPBYTECOUNTS: return kStripCounts;
        case TIFFTAG_TILEBYTECOUNTS: return kTileCounts;     case TIFFTAG_SUBIFD: return kSubIFD;
        case TIFFTAG_IMAGEDESCRIPTION: return kDescription;  default: return kOther;
    }
}

// The strips or tiles of an uncompressed image and the bytes that the rows of each need, as TIFFVStripSize64 and
// TIFFTileSize64 count them. chunks is 0 where the entries do not give them.
struct RawChunks {
    uint64_t chunks = 0;
    uint64_t rows = 1, high = 1, perPlane = 1, rowBytes = 0, step = 1;   // (step: the rows that rowBytes hold)
    uint64_t planes = 1, full = 0, last = 0;   // (the bytes of a whole strip or tile, and of a plane's last one)
    bool tiled = false;
    RawChunks(const uint64_t* v, bool tiled) : tiled(tiled) {
        const uint64_t cols = tiled ? v[kTileWide] : v[kWide];
        planes = v[kPlanar] == PLANARCONFIG_SEPARATE ? v[kSamples] : 1;
        rows = tiled ? v[kTileHigh] : std::min(v[kRowsPerStrip], v[kHigh]);
        high = v[kHigh];
        if(v[kCompression] != COMPRESSION_NONE || !v[kWide] || !high || !cols || !rows || !v[kBits] || !v[kSamples] || !v[kPlanar]) return;
        if(std::max(std::max(v[kWide], high), std::max(cols, rows)) > UINT32_MAX || std::max(v[kBits], v[kSamples]) > UINT16_MAX) return;
        // (32 + 16 + 16 bits at most: no product here is past 64)
        uint64_t samples = cols*(planes > 1 ? 1 : v[kSamples]);
        if(v[kPhotometric] == PHOTOMETRIC_YCBCR && v[kPlanar] != PLANARCONFIG_SEPARATE){   // one Cb and Cr for each block of pixels
            const uint64_t across = v[kSubsampling] & 0xFFFF, down = v[kSubsampling] >> 16;
            if(v[kSamples] != 3 || (across != 1 && across != 2 && across != 4) || (down != 1 && down != 2 && down != 4)) return;
            samples = ((cols - 1)/across + 1)*(across*down + 2);
            step = down;
        }
        rowBytes = samples*v[kBits]/8 + (samples*v[kBits] % 8 != 0);
        const uint64_t down = rows >= high ? 1 : (high - 1)/rows + 1;
        perPlane = down*(tiled ? (v[kWide] - 1)/cols + 1 : 1);
        chunks = planes > 1 && perPlane > UINT64_MAX/planes ? UINT64_MAX : perPlane*planes;
        full = bytesOf(rows);
        last = tiled ? full : bytesOf(high - (down - 1)*rows);   // (which may have fewer rows; a tile never has)
    }
    // (no division for each of a file's many strips: they took a good part of the check's time)
    uint64_t bytes(uint64_t i) const { return last == full || (planes > 1 ? i % perPlane : i) != perPlane - 1 ? full : last; }
private:
    uint64_t bytesOf(uint64_t r) const {
        const uint64_t n = step > 1 ? (r - 1)/step + 1 : r;   // (32 bits at most, as rowBytes nearly always)
        return rowBytes > UINT32_MAX && rowBytes > UINT64_MAX/n ? UINT64_MAX : rowBytes*n;
    }
};

// One directory: its entries, and that its image's data, and its SubIFDs', are in the file: whole, all of them, read from
// the file, and end_ is then the end of all that belongs to it; else what came in with the directory, without a read more,
// and suspect_ is set where a strip or tile seems to end past the file. (Reading every table of a stack with many strips
// took several times as long as the append itself, from network storage above all.) next: the directory it
// links to, linkAt: where that link is.
bool AppendFile::directory(uint64_t off, bool main, bool whole, uint64_t& next, uint64_t& linkAt, First* first, std::string& why){
    const uint64_t head = big_ ? 8 : 2, entry = big_ ? 20 : 12, valueAt = big_ ? 12 : 8, room = big_ ? 8 : 4;
    why = "its directories are damaged, or the file is cut short: it holds slices that cannot be reached";
    const uint8_t* p = get(dirWindow_, off, head);
    if(!p) return false;
    const uint64_t n = number(p, (int)head);
    if(!n || n > 0xFFFF) return false;
    p = get(dirWindow_, off, head + n*entry + (main ? linkBytes_ : 0));
    if(!p) return false;
    linkAt = off + head + n*entry;
    next = main ? number(p + head + n*entry, linkBytes_) : 0;
    whole = whole || !next;   // (the last directory, always, and its SubIFDs)
    if(whole) end_ = std::max(end_, linkAt + (main ? linkBytes_ : 0));
    // The last directory's link is what the append changes: nothing that belongs to its image, or to its SubIFDs', may lie
    // there, as it does where the directory's number of entries is damaged (it would change without a word). The header
    // cannot: a directory has an entry at least, and its link is then behind it.
    if(main) change_ = next ? UINT64_MAX : linkAt;
    auto changes = [&](uint64_t at, uint64_t bytes){ return change_ != UINT64_MAX && at < change_ + linkBytes_ && change_ < at + bytes; };
    static const char* const linkInData = "its directories are damaged: the last one's link lies in its image data or in its tables";
    Array offsets, counts, subs;
    bool width = false, length = false, hasOffsets = false, hasCounts = false;
    uint64_t v[kNumbers] = {0, 0, 1, COMPRESSION_NONE, 0, 1, UINT32_MAX, PLANARCONFIG_CONTIG, 0, 0, 2 | 2 << 16};   // (what a missing one means)
    uint32_t seen = 0;
    bool tiled = false;
    for(uint64_t i = 0; i < n; i++){
        const uint8_t* e = p + head + i*entry;
        const uint64_t tag = number(e, 2);
        width = width || tag == TIFFTAG_IMAGEWIDTH;
        length = length || tag == TIFFTAG_IMAGELENGTH;
        hasOffsets = hasOffsets || tag == TIFFTAG_STRIPOFFSETS || tag == TIFFTAG_TILEOFFSETS;
        hasCounts = hasCounts || tag == TIFFTAG_STRIPBYTECOUNTS || tag == TIFFTAG_TILEBYTECOUNTS;
        // (one that is there twice: the first counts, as in libtiff)
        const int kind = entryKind(tag);
        const bool want = kind != kOther && !(seen >> kind & 1) && (main || kind != kSubIFD) && (first || kind != kDescription);
        seen |= 1u << kind;
        tiled = tiled || kind == kTileWide || kind == kTileHigh;
        if(!want && !whole) continue;
        Array a;
        a.type = number(e + 2, 2);
        a.n = number(e + 4, big_ ? 8 : 4);
        if(whole){
            const uint64_t size = a.type <= 18 ? (uint64_t)"\0\1\1\2\4\10\1\1\2\4\10\4\10\4\0\0\10\10\10"[a.type] : 0;
            const uint64_t at = number(e + valueAt, (int)room);
            if(size && a.n > room/size && at <= old_ && a.n <= (old_ - at)/size) end_ = std::max(end_, at + a.n*size);
        }
        if(!want) continue;
        // (libtiff takes signed numbers too)
        switch(a.type){
            case TIFF_BYTE: case TIFF_ASCII: case TIFF_SBYTE: a.bytes = 1; break;
            case TIFF_SHORT: case TIFF_SSHORT: a.bytes = 2; break;
            case TIFF_LONG: case TIFF_IFD: case TIFF_SLONG: a.bytes = 4; break;
            case TIFF_LONG8: case TIFF_IFD8: case TIFF_SLONG8: a.bytes = 8; break;
            default: a.bytes = 0;
        }
        if(kind < kNumbers) v[kind] = 0;   // (until it is read: not known)
        if(!a.n || !a.bytes) continue;
        const bool here = a.n <= room && a.n*a.bytes <= room;   // (in the entry, which has been read)
        a.at = here ? off + head + i*entry + valueAt : number(e + valueAt, (int)room);
        if(!here && (a.at > old_ || a.n > (old_ - a.at)/a.bytes)) return false;
        if(whole && changes(a.at, a.n*a.bytes)){ why = linkInData; return false; }
        if(kind == kStripOffsets || kind == kTileOffsets) offsets = a;
        else if(kind == kStripCounts || kind == kTileCounts) counts = a;
        else if(kind == kSubIFD) subs = a;
        else if(kind == kDescription){
            const uint64_t k = std::min<uint64_t>(a.n, (uint64_t)1 << 20);
            const uint8_t* t = get(countWindow_, a.at, k);
            if(!t) return false;
            first->description.assign((const char*)t, strnlen((const char*)t, (size_t)k));
        }
        else if(here || whole || (a.at >= dirWindow_.at && a.at + a.bytes <= dirWindow_.at + dirWindow_.bytes)){
            // (several samples' bits: the first one's, since libtiff takes only samples of the same)
            const uint64_t k = kind == kSubsampling ? 2 : 1;
            uint64_t two[2] = {0, 0};
            if(k <= a.n){
                if(here) for(uint64_t j = 0; j < k; j++) two[j] = number(e + valueAt + j*a.bytes, a.bytes);
                else if(!array(a, countWindow_, 0, k, two)) return false;
                v[kind] = k == 1 ? two[0] : two[0] > 4 || two[1] > 4 ? 0 : two[0] | two[1] << 16;
            }
        }
    }
    if(first){ first->compression = v[kCompression]; first->samples = v[kSamples]; first->planar = v[kPlanar]; first->tiled = tiled; }
    // (libtiff stops at a directory without these, so that slices linked behind it would be reached by no reader; it
    // works out the byte counts itself where each sample's plane, or the image, is one strip)
    if(main && (!width || !length || !hasOffsets || (!hasCounts && offsets.n > 1 && offsets.n != v[kSamples]))){
        why = "one of its directories lacks the image's size or where its data is, and slices added behind it could not be reached";
        return false;
    }
    // An uncompressed strip or tile is as long as its rows need, whatever byte count the file gives: a reader reads that much,
    // and where the file ends before, it says so, but once there are new slices it would take their bytes for the missing
    // ones. A compressed one, or one whose size is not known here, is as long as its byte count.
    const RawChunks raw(v, tiled);
    // (after the entries: a SubIFD's directory is read through the same window)
    const uint64_t kAtOnce = 256;
    uint64_t at[kAtOnce], bytes[kAtOnce];
    const uint64_t strips = std::min(offsets.n, raw.chunks ? raw.chunks : counts.n);
    if(!whole){
        const uint64_t from = dirWindow_.at, to = from + dirWindow_.bytes;
        auto cameIn = [&](const Array& a){ return a.bytes && a.at >= from && a.at < to ? (to - a.at)/a.bytes : 0; };
        const uint64_t withPlace = std::min(strips, cameIn(offsets)), withSize = cameIn(counts);
        for(uint64_t i = 0; i < withPlace && !suspect_; i++){
            const uint64_t place = number(&dirWindow_.buf[(size_t)(offsets.at - from + i*offsets.bytes)], offsets.bytes);
            const uint64_t size = raw.chunks ? raw.bytes(i) : i < withSize ? number(&dirWindow_.buf[(size_t)(counts.at - from + i*counts.bytes)], counts.bytes) : 1;
            suspect_ = place && size && (place > old_ || size > old_ - place);
        }
        why.clear();
        return true;
    }
    for(uint64_t i = 0; i < strips; i += kAtOnce){
        const uint64_t k = std::min(kAtOnce, strips - i);
        if(!array(offsets, offsetWindow_, i, k, at) || (!raw.chunks && !array(counts, countWindow_, i, k, bytes))) return false;
        if(raw.chunks) for(uint64_t j = 0; j < k; j++) bytes[j] = raw.bytes(i + j);
        for(uint64_t j = 0; j < k; j++)
            if(at[j] && bytes[j] && (at[j] > old_ || bytes[j] > old_ - at[j])){
                // (appended to, the missing bytes would be read from the new slices' data)
                why = "it is cut short: it ends before its image data does";
                return false;
            }
            else if(at[j]){
                if(bytes[j] && changes(at[j], bytes[j])){ why = linkInData; return false; }
                end_ = std::max(end_, at[j] + bytes[j]);
            }
    }
    for(uint64_t i = 0; i < subs.n; i++){
        uint64_t sub = 0, a = 0, b = 0;
        if(!array(subs, offsetWindow_, i, 1, &sub)) return false;
        if(sub && !directory(sub, false, true, a, b, NULL, why)) return false;
    }
    why.clear();
    return true;
}

bool AppendFile::check(uint64_t slices, uint64_t sampleBytes, uint64_t rawBytes, std::string& why){
    old_ = (uint64_t)file_.size();
    const uint8_t* h = get(dirWindow_, 0, std::min<uint64_t>(old_, 8));
    const uint16_t one = 1;
    const bool hostLittle = *(const uint8_t*)&one == 1;
    const bool little = h && old_ >= 4 && h[0] == 'I' && h[1] == 'I', bigEnd = h && old_ >= 4 && h[0] == 'M' && h[1] == 'M';
    swab_ = little != hostLittle;
    const uint64_t version = little || bigEnd ? number(h + 2, 2) : 0;
    if(version != 42 && version != 43){ why = "it is not a TIFF file"; return false; }
    big_ = version == 43;
    linkBytes_ = big_ ? 8 : 4;
    const uint64_t firstAt = big_ ? 8 : 4;   // (where the header's link to the first directory is)
    h = get(dirWindow_, 0, big_ ? 16 : 8);
    if(!h){ why = "it is cut short: it ends in its header"; return false; }
    if(big_ && (number(h + 4, 2) != 8 || number(h + 6, 2) != 0)){ why = "it is not a TIFF file (a BigTIFF header with offsets that are not of 8 bytes)"; return false; }
    // (strips are written as they are, in this machine's byte order)
    if(swab_ && sampleBytes > 1){
        why = std::string("it is in the other byte order (") + (bigEnd ? "big" : "little")
              + "-endian), and only slices of 8-bit samples can be added to such a file (read it and write it with mode \"w\")";
        return false;
    }
    First first;
    const uint64_t firstDir = number(h + firstAt, linkBytes_);
    // Every directory is walked, and the last one checked whole. The file ends with what belongs to that one, as every
    // writer that adds a slice after the other leaves it (cpp-tiff in each mode, libtiff, tifffile), or else another
    // slice's data, or anything else, lie at its end and may be cut off: then each directory is checked whole, in a
    // second walk. (So one thing is not seen: data missing in a file that ends where the last slice's do, such as one cut
    // exactly there, or a damaged entry of an earlier slice, where the tables that say so did not come in with their
    // directories, or are those of an earlier slice's SubIFDs. Slices added to such a file would lie where the missing data should.)
    for(bool whole : {false, true}){
        linkAt_ = firstAt;
        dirs_ = end_ = 0;
        suspect_ = false;
        // (seen: a directory of the last 2^k, to find a chain that goes in a circle)
        uint64_t dir = firstDir, seen = 0, power = 1, lap = 0;
        while(dir){
            uint64_t next = 0;
            if(dir == seen){ why = "its directories are damaged: they go in a circle"; return false; }
            if(lap == power){ seen = dir; power *= 2; lap = 0; }
            lap++;
            if(!directory(dir, true, whole, next, linkAt_, dirs_ ? NULL : &first, why)) return false;
            if(swab_ && big_) TIFFSwabLong8(&dir);
            uint32_t dir4 = (uint32_t)dir;
            if(swab_ && !big_) TIFFSwabLong(&dir4);
            if(big_) memcpy(last_, &dir, 8);
            else memcpy(last_, &dir4, 4);
            dirs_++;
            dir = next;
        }
        // (end_ is past the end where a strip of no bytes is: the difference is then a large number)
        if(dirs_ < 2 || (!suspect_ && old_ - end_ <= kPadding)) break;
    }
    // Slices behind one directory: ImageJ's stacks (the readers' rule, see getTiffInfo), and tifffile's truncated ones
    if(dirs_ == 1 && first.compression == COMPRESSION_NONE && !first.tiled){
        const char* d = first.description.c_str();
        const char* images = strstr(d, "ImageJ") && !(first.samples > 1 && first.planar == PLANARCONFIG_SEPARATE) ? strstr(d, "images=") : NULL;
        const uint64_t n = images ? strtoull(images + 7, NULL, 10) : 0;
        if(n > 1 || strstr(d, "\"truncated\": true")){
            why = std::string(n > 1 ? "it is an ImageJ stack of " + std::to_string(n) + " slices" : "it is a stack")
                  + " with a directory for the first only, and slices added after it would hide the others from every reader"
                    " (read it and write it with mode \"w\")";
            return false;
        }
    }
    if(dirs_ > kMaxDirectories || slices > kMaxDirectories - dirs_){
        why = "it would hold more than " + std::to_string(kMaxDirectories) + " slices, the most that libtiff reads";
        return false;
    }
    // (a directory of gray strips has 11 entries at least)
    if(!big_ && (old_ > kClassicMax || rawBytes > kClassicMax - old_ || slices*(6 + 11*12) > kClassicMax - old_ - rawBytes)){
        why = tooBigText();
        return false;
    }
    return true;
}

static tmsize_t afRead(thandle_t h, void* p, tmsize_t n){ return static_cast<AppendFile*>(h)->read(p, n); }
static tmsize_t afWrite(thandle_t h, void* p, tmsize_t n){ return static_cast<AppendFile*>(h)->write(p, n); }
static toff_t afSeek(thandle_t h, toff_t off, int whence){ return static_cast<AppendFile*>(h)->seek(off, whence); }
static int afClose(thandle_t h){ return static_cast<AppendFile*>(h)->close(); }
static toff_t afSize(thandle_t h){ return static_cast<AppendFile*>(h)->size(); }
static int afMap(thandle_t, void**, toff_t*){ return 0; }
static void afUnmap(thandle_t, void*, toff_t){}

// ("a", not "a8": with the 8, libtiff took a classic file for a BigTIFF and wrote the 8-byte link to the first new slice at
// byte 8, over the data of a file that MATLAB's imwrite, ImageJ or tifffile wrote, where no reader finds it)
TIFF* AppendFile::open(const char* name){
    pos_ = 0;
    return TIFFClientOpen(name, "a", (thandle_t)this, afRead, afWrite, afSeek, afClose, afSize, afMap, afUnmap);
}

// patch, linkBytes_ bytes of the file at `at`, over what was read of it from off
void AppendFile::overlay(void* data, uint64_t off, uint64_t n, uint64_t at, const uint8_t* patch) const {
    const uint64_t a = std::max(off, at), b = std::min(off + n, at + (uint64_t)linkBytes_);
    if(a < b) memcpy(static_cast<uint8_t*>(data) + (a - off), patch + (a - at), (size_t)(b - a));
}

tmsize_t AppendFile::read(void* data, tmsize_t size){
    tmsize_t k = size;
    // (the header and the last directory, which check() has read: the old file is written to last)
    if(size > 0 && pos_ >= dirWindow_.at && pos_ + (uint64_t)size <= dirWindow_.at + dirWindow_.bytes)
        memcpy(data, &dirWindow_.buf[(size_t)(pos_ - dirWindow_.at)], (size_t)size);
    else{
        file_.seek((toff_t)pos_, SEEK_SET);
        k = file_.read(data, size);
    }
    if(k <= 0) return k;
    if(dirs_) overlay(data, pos_, (uint64_t)k, big_ ? 8 : 4, last_);
    if(held_) overlay(data, pos_, (uint64_t)k, linkAt_, link_);
    pos_ += (uint64_t)k;
    return k;
}

tmsize_t AppendFile::write(const void* data, tmsize_t size){
    if(size <= 0 || dead_) return size;
    if(pos_ < old_){
        // (nothing else of the old file is ever written)
        if(pos_ != linkAt_ || size != linkBytes_ || held_) return -1;
        memcpy(link_, data, (size_t)size);
        held_ = true;
        pos_ += (uint64_t)size;
        return size;
    }
    if(!big_ && ((uint64_t)size > kClassicMax || pos_ > kClassicMax - (uint64_t)size)){ tooBig_ = true; return -1; }
    file_.seek((toff_t)pos_, SEEK_SET);
    const tmsize_t k = file_.write(data, size);
    if(k > 0) pos_ += (uint64_t)k;
    return k;
}

toff_t AppendFile::seek(toff_t off, int whence){
    pos_ = whence == SEEK_SET ? off : whence == SEEK_CUR ? pos_ + off : file_.size() + off;
    return pos_;
}

bool AppendFile::commit(){
    if(!held_ || !file_.flush()) return false;
    file_.seek((toff_t)linkAt_, SEEK_SET);
    return file_.write(link_, linkBytes_) == linkBytes_;
}

void AppendFile::abandon(){
    dead_ = true;
    file_.cut(old_);
}

bool AppendFile::undo(const char* path) const {
    PlainFile f;
    const uint8_t none[8] = {0};
    if(!f.open(path)) return false;
    f.seek((toff_t)linkAt_, SEEK_SET);
    const bool linked = f.write(none, linkBytes_) != linkBytes_;
    return f.cut(old_) && !linked && f.close() == 0;
}
