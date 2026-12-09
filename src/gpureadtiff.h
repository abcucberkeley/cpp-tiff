#ifndef GPUREADTIFF_H
#define GPUREADTIFF_H
#include <cstdint>
#include <string>
#include <vector>

// Reading TIFF files straight into GPU memory (NVIDIA GPUs, CUDA): each strip's (or tile's) stored bytes
// are read on the host, copied to the GPU as they are and decompressed there (zstd and deflate with
// nvCOMP, LZW, which nvCOMP does not have, with cpp-tiff's own decoder; the other codecs are decoded on
// the host, into the same copy), and the GPU undoes the horizontal predictor, swaps the bytes of
// big-endian files and puts each strip in its place: what readTiffParallelInfo gives, in GPU memory, for
// when the data is needed on the GPU anyway. Damaged files fail as readTiffParallelInfo fails, as far as
// these checks find the damage: a zstd frame's structure (headers, block sizes and layouts) is checked on
// the host before nvCOMP is given it, a frame with a content checksum is read on the CPU (which checks it;
// nvCOMP does not), deflate strips' Adler-32 is checked on the GPU, a strip that is not all inside the file,
// or that claims more stored bytes than any encoder makes of it, goes to the CPU reader or the host decoder.
// Without a content checksum (libtiff's and cpp-tiff's zstd strips have none), damage inside a frame's
// entropy-coded data can decode to wrong values without an error: on the CPU too, when the damaged data
// still decodes, and on the GPU possibly also where zstd's own decoder would stop at it, since nvCOMP checks
// less of the data as it decodes.
//
// Needs, at run time only, an NVIDIA driver, which cpp-tiff loads on the first GPU read, and for zstd and
// deflate strips nvCOMP 5 or 6 (pip install "nvidia-libnvcomp-cu12>=5,<7", or set CPPTIFF_NVCOMP_LIBRARY to
// its libnvcomp file), which it loads when a read first has such strips: without it they are decoded on the
// host. cpp-tiff builds and runs without either. Supported on Linux for now; macOS has no NVIDIA GPUs
// (gpuReadTiffAvailable says why a machine cannot read). In a child made by fork() after the parent used
// CUDA, CUDA cannot be used: the reads fail and say so.
//
// Environment variables: CPPTIFF_NVCOMP_LIBRARY (nvCOMP's library file); CPPTIFF_GPU_TIMEOUT (seconds a
// read waits for the GPU before it fails, 0 for no limit; by default 30 plus 1 per 50 MB: nvCOMP can hang
// on damaged data); CPPTIFF_GPU_PART_MAX_MB (a read goes to the GPU in parts of at most this many MB of
// stored and decoded bytes, so that reading the next part overlaps the GPU's work on the one before and a
// read's own buffers stay small next to its output; by default about 4 compressed strips for each of the
// GPU's multiprocessors, 256 MB to 1 GB and at most an eighth of its free memory); CPPTIFF_GPU_LZW=0 (LZW
// strips are decoded on the host instead); CPPTIFF_GPU_STRICT=1 (for tests: a read that would be read on
// the CPU, or whose zstd or deflate strips would be decoded on the host for want of nvCOMP, fails instead).

// Whether GPU reads (and writes) can run here: an NVIDIA GPU and a driver that works, which this starts (a child
// made by fork() after it cannot use CUDA); if not, why. nvCOMP is not needed for this (see above).
bool gpuReadTiffAvailable(std::string &why);

// Where to load nvCOMP from (a libnvcomp file), before a GPU read or write first loads it
void gpuReadTiffSetNvcompLibrary(const std::string &path);

// Frees the GPU memory and pinned host memory that GPU reads and writes (gpuwritetiff.h) keep for the next call: a
// read's or a write's buffers for two of its parts (after a write of zstd strips, several GB of GPU memory; parts are
// sized to the GPU). The next call makes new ones. Buffers of reads and writes running at the time are left to them.
// After a context is reset (MATLAB's reset(gpuDevice), cudaDeviceReset) or destroyed, the next call sees that its
// buffers went with it and makes new ones: nothing is to be freed then.
void gpuReleaseBuffers();

// One file to read: its slices (all of them, or zRange: {first} or {first, end}, as for
// readTiffParallelInfo) and the GPU memory they go to, every read's in one CUDA context (the device's
// primary context for memory that CUDA runtime users such as PyTorch, CuPy and MATLAB allocate)
struct GpuTiffRead {
    std::string fileName;
    std::vector<uint64_t> zRange;
    void* out;
};

// Reads the files' slices into their GPU memory, row-major (z, y, x[, c]), or with flipXY column-major
// (y, x[, c], z) as MATLAB has it, with the GPU work on stream (a CUstream / cudaStream_t, nullptr for the
// default stream, CU_STREAM_PER_THREAD for the calling thread's) after the work queued on it before, and returns
// once it is done (an error included: none of its work writes into the outputs after it returns): 0, or 1 with the
// reason in errString. threads: the host
// threads that read and decode (0: the call's threads, as for readTiffParallelInfo). The reads go to the
// GPU together, which does its work best in big batches. A file the GPU does not decode (strips nvCOMP
// rejects or the checks above refuse, or a layout the GPU path does not take) is read on the CPU and copied.
uint8_t gpuReadTiff(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threads,
                    std::string &errString);

#endif
