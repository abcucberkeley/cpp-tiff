#ifndef GPUWRITETIFF_H
#define GPUWRITETIFF_H
#include <cstdint>
#include <string>
#include "gpureadtiff.h"

// Writing TIFF files from GPU memory (NVIDIA GPUs, CUDA): writeTiffParallelWrapper's write, with the data
// taken from the GPU. The GPU puts MATLAB's column-major data in the file's row order, and compresses zstd
// strips with nvCOMP (at nvCOMP's one level: the files read as the CPU writer's do, with other bytes). LZW,
// which nvCOMP does not have, and uncompressed strips are copied to the host a part at a time, the LZW ones
// compressed there as the CPU writer compresses them: those files are the CPU writer's, byte for byte. The
// file is written on the host as the CPU writer writes it (with its strips), while the GPU works on the next
// part.
//
// Needs, at run time only, what GPU reads need (gpureadtiff.h): an NVIDIA driver, and for zstd strips compressed
// on the GPU nvCOMP 5 or 6, loaded when a write first compresses zstd (without it they are compressed on the host,
// as CPPTIFF_GPU_WRITE_HOST=1 has them).
// Supported on Linux for now. Environment variables: CPPTIFF_GPU_WRITE_PART_MB (a write goes to the GPU in
// parts of at most this many MB of its data, so that writing one part overlaps the GPU's work on the next
// and the write's own buffers stay small; by default 256, and for zstd about 6 strips for each of the GPU's
// multiprocessors, up to 2 GB, so that nvCOMP has enough of them at once, and at most a 24th of the GPU's free memory
// as the library last asked it, as for reads (gpureadtiff.h)); CPPTIFF_GPU_PROFILE (each write prints where its time
// went to stderr, the limit, that free memory and the process's queries); CPPTIFF_GPU_TIMEOUT (as for reads);
// CPPTIFF_GPU_WRITE_HOST=1 (for tests: zstd strips are compressed on the host too); CPPTIFF_GPU_STRICT=1 (a
// write whose zstd strips would be compressed on the host for want of nvCOMP, or of GPU memory for nvCOMP's compressor
// (below), fails instead; writes on the host for other reasons, such as tiles, still go); CPPTIFF_NVCOMP=0 (as for
// reads).
// GPU memory: a write short of GPU memory makes room and cuts its parts as a read does (gpureadtiff.h, at
// gpuReleaseTiffBuffers), down to 8 MB or one strip, before its writer starts; a write that starts on that GPU while
// another call there short of GPU memory waits for room waits before it begins, as a read does, up to its own time
// limit (its default where CPPTIFF_GPU_TIMEOUT is 0). nvCOMP's compressor needs its own GPU memory however small the
// part (about 380 MiB on a 12 GB GPU), so a zstd write that cannot have it compresses its strips on the host instead,
// as a write without nvCOMP does (the same values; said once in a process on stderr, and by CPPTIFF_GPU_PROFILE),
// unless CPPTIFF_GPU_STRICT=1, with which it fails ("... Not enough GPU memory for this write (...); CPPTIFF_GPU_STRICT
// is set: ..."). A write that fails for want of GPU memory has not touched the file (a new one is not made, one
// appended to is unchanged). Packed zstd strips that find no GPU memory are copied back one by one. A GPU's first zstd
// write is nvCOMP's compressor's start there, which is made only with 16 MiB free (else the write compresses on the
// host, or fails if strict, as above; for a second after, the writes in that context compress on the host without asking
// the driver): nvCOMP keeps a start that found no memory, see gpureadtiff.h. With nvCOMP 5, whose compressor starts at
// a write's first compression, after its parts are queued, a start that fails there also fails the writes then
// compressing for the first time in that context, once, with that start's error; such a write leaves the slices it
// finished before the error, each right, and no other (as any write cut short): write the file again.

// Whether GPU writes can run here; if not, why
bool gpuWriteTiffAvailable(std::string &why);

// Writes z slices of x by y pixels of samples samples (1 grayscale, 3 RGB, 4 RGBA) of bits bits (8, 16, 32 or
// 64; sampleFormat as for writeTiffParallelWrapper, 0 to derive it from bits) from data, GPU memory holding
// them row-major (z, y, x[, c]), or with flipXY column-major (y, x[, c], z) as MATLAB has it, to fileName
// (mode "w", "wc" or "a", as for writeTiffParallelWrapper), compressed as compression says ("lzw", "zstd" or
// "none"), in strips (tileSize 0) or tiles of tileSize pixels, with the GPU work on stream (a CUstream /
// cudaStream_t, nullptr for the default stream) after the work queued on it before; returns once the file is
// written: 0, or 1 with the reason in errString. When its GPU work may still run as it returns, errString says "its work
// may still read the data" (match on that): after "the GPU did not finish this write within CPPTIFF_GPU_TIMEOUT (<n>
// s)" (as for reads), or "could not confirm that the GPU finished this write (<CUDA error>)"; keep the data alive and
// unchanged then, and later GPU reads and writes on that GPU fail at once until that work ends (see gpureadtiff.h). threads: the
// host threads that compress strips nvCOMP does not (0: the call's threads, as for writeTiffParallelWrapper). A tiled
// write is copied to the host whole (a copy CPPTIFF_GPU_TIMEOUT does not bound) and written by the CPU writer.
// CUDA graphs: as for reads (gpureadtiff.h). A write runs beside a stream capture in any thread and leaves it valid;
// one given a stream that is being captured, or the legacy default stream while a stream that synchronizes with it is
// being captured, fails before it queues anything ("GPU: GPU write of "<file>": the stream given to this write is being
// captured into a CUDA graph ...", "... this write was given the legacy default stream ..."), with the capture as it
// was. A tiled write's copy on stream, waited for, is made after that check, as a read's copy of a file read on the CPU.
// Exceptions: as for reads (gpureadtiff.h): std::bad_alloc where host memory runs out, before the write's context is
// known or once it had it (that context then marked "cannot tell"). Treat any exception from it as an error that says
// its work may still read the data.
uint8_t gpuWriteTiff(const char* fileName, const void* data, const uint64_t x, const uint64_t y, const uint64_t z,
                     const uint64_t bits, const uint64_t samples, const uint16_t sampleFormat,
                     const std::string &compression, const char* mode, const bool flipXY, const uint64_t tileSize,
                     void* stream, const int threads, std::string &errString);

// gpuWriteTiff with GPU memory lent for its GPU buffers (scratch, of the data's context; nullptr: none, as the call
// above): see GpuTiffScratch (gpureadtiff.h) for the contract. The buffers a write's parts share (the strips gathered,
// nvCOMP's output and temporary memory) and both slots' tables are laid out in the block together, the packed strips of
// the part that is packing from its end; pinned host memory stays the library's.
uint8_t gpuWriteTiff(const char* fileName, const void* data, const uint64_t x, const uint64_t y, const uint64_t z,
                     const uint64_t bits, const uint64_t samples, const uint16_t sampleFormat,
                     const std::string &compression, const char* mode, const bool flipXY, const uint64_t tileSize,
                     void* stream, const int threads, std::string &errString, GpuTiffScratch* scratch);

#endif
