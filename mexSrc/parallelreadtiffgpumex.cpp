// parallelReadTiffGPU(file) or parallelReadTiffGPU(file, [first last]): parallelReadTiff's read, into a gpuArray (the
// Parallel Computing Toolbox's GPU arrays), for data that is needed on the GPU anyway: the strips' stored bytes are read
// here, copied to the GPU and decompressed there (zstd and deflate with nvCOMP, LZW with cpp-tiff's own GPU decoder, the
// other codecs on the CPU),
// and put in MATLAB's layout, (y, x, z) or (y, x, c, z) for color, by the GPU (gpureadtiff.h). The values are
// parallelReadTiff's. Needs an NVIDIA GPU; zstd and deflate are decompressed on the GPU with nvCOMP, and on the CPU
// without it (see gpureadtiff.h; setenv('CPPTIFF_NVCOMP_LIBRARY', <libnvcomp file>) before the first read tells it where
// nvCOMP is). Linux only for now.
#if defined(__linux__)
#include <cxxabi.h>
#endif
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>
#include "mex.h"
#include "gpu/mxGPUArray.h"
#include "../src/gpureadtiff.h"
#include "../src/helperfunctions.h"
#include "tiffmexargs.h"
#include "tiffmexgpu.h"

// At clear (of this MEX file, or clear mex) and when MATLAB exits, the GPU memory GPU reads and writes keep for the next
// call is freed (gpuReleaseTiffBuffers). After reset(gpuDevice), which frees it all, the next call makes new buffers.
static void releaseAtClear(){ gpuReleaseTiffBuffers(); }

// Outputs of reads whose GPU work may still write into them (an error that says "its work may still write into
// out": a timeout, or a CUDA error while waiting for that work): kept, never destroyed, and this MEX file locked, so
// that MATLAB never hands their memory on while that work may still write there
static std::vector<mxGPUArray*> keptAfterLostWork;

void mexFunction(int nlhs, mxArray *plhs[],
                 int nrhs, const mxArray *prhs[])
{
    static bool registered = false;
    if(!registered){
        mexAtExit(releaseAtClear);
        registered = true;
    }
    if(nrhs < 1 || nrhs > 2) mexErrMsgIdAndTxt("tiff:inputError","This function takes one or two arguments only");
    const std::string name = mexFileName(prhs[0]);
    const char* const fileName = name.c_str();

    if(mxInitGPU() != MX_GPU_SUCCESS) mexErrMsgIdAndTxt("tiff:gpuError","No GPU MATLAB can use (mxInitGPU failed)");
    std::string why;
    if(!gpuReadTiffAvailable(why)) mexErrMsgIdAndTxt("tiff:gpuError","GPU reads are not available: %s",why.c_str());

    TiffInfo info;
    const uint8_t bad = getTiffInfo(fileName, info);
    if(bad == 1) mexErrMsgIdAndTxt("tiff:inputError","File \"%s\" cannot be opened",fileName);
    if(bad && nrhs == 1) mexErrMsgIdAndTxt("tiff:cutShort","%s",tiffCutShort(fileName, info, "the range [1 " + std::to_string(info.z) + "]").c_str());
    uint64_t z = info.z, startSlice = 0;
    std::vector<uint64_t> zRange;
    if(nrhs == 2){
        mexSliceRange(prhs[1], info.z, startSlice, z);
        zRange = {startSlice, startSlice + z};
    }

    // (an ImageJ stack whose slices cannot all be in the file, as a damaged images= count claims: the reader's error,
    // before a gpuArray of that size is made for it, which failed for want of GPU memory instead)
    if(info.imageJ){
        uint64_t need = 0;
        struct stat st;
        if(__builtin_mul_overflow(info.x, info.y, &need) || __builtin_mul_overflow(need, info.samples*(info.bits/8), &need) ||
           __builtin_mul_overflow(need, startSlice + z, &need) || (stat(fileName, &st) == 0 && need > (uint64_t)st.st_size))
            mexErrMsgIdAndTxt("tiff:tiffError","File \"%s\" ends before its image data does",fileName);
    }

    // MATLAB's layout: (y, x, z), or (y, x, c, z) for color
    std::vector<mwSize> dim = {(mwSize)info.y, (mwSize)info.x};
    if(info.samples > 1) dim.push_back((mwSize)info.samples);
    dim.push_back((mwSize)z);
    const uint64_t bits = info.bits, fmt = info.sampleFormat;
    mexRefuseHalf(info, fileName);
    mxClassID classID = mxUINT8_CLASS;
    if(bits == 8)       classID = fmt == 2 ? mxINT8_CLASS : mxUINT8_CLASS;
    else if(bits == 16) classID = fmt == 2 ? mxINT16_CLASS : mxUINT16_CLASS;
    else if(bits == 32) classID = fmt == 3 ? mxSINGLE_CLASS : fmt == 2 ? mxINT32_CLASS : mxUINT32_CLASS;
    else if(bits == 64) classID = fmt == 3 ? mxDOUBLE_CLASS : fmt == 2 ? mxINT64_CLASS : mxUINT64_CLASS;
    else mexErrMsgIdAndTxt("tiff:dataTypeError","Data type not suppported");

    mxGPUArray* out = mxGPUCreateGPUArray((mwSize)dim.size(), dim.data(), classID, mxREAL, MX_GPU_DO_NOT_INITIALIZE);
    if(!out) mexErrMsgIdAndTxt(CPPTIFF_MEX_GPU_ERROR_ID, "%s", CPPTIFF_GPU_ERROR_PREFIX "Out of GPU memory");
    // (on MATLAB's device, with the GPU work on the default stream, done when gpuReadTiff returns)
    std::string err;
    // (an exception out of gpuReadTiff, which it throws for want of host memory, its work possibly still running: taken
    // as such an error, the out kept and this MEX file locked, with a literal text, as host memory may be short)
    uint8_t r = 1;
    bool escaped = false;
    // (with out's size: the file can have been changed since it was looked at above)
    std::vector<uint64_t> outBytes{bits/8};
    for(const mwSize n : dim) outBytes[0] *= n;
    try{ r = gpuReadTiff({GpuTiffRead{fileName, zRange, mxGPUGetData(out)}}, true, nullptr, 0, err, nullptr, &outBytes); }
#if defined(__linux__)
    // (a thread's cancellation unwinds on through: glibc's forced unwind must not be caught for good)
    catch(abi::__forced_unwind&){ throw; }
#endif
    catch(...){ escaped = true; }
    if(escaped){
        mexLock();
        // (the out leaked, which keeps it too, should even this fail)
        try{ keptAfterLostWork.push_back(out); } catch(...){}
        mexErrMsgIdAndTxt(CPPTIFF_MEX_GPU_ERROR_ID, "%s", CPPTIFF_GPU_ERROR_PREFIX "could not confirm that the GPU finished this read (an "
                          "exception left it, for want of host memory); its work may still write into out");
    }
    if(r){
        if(err.find("its work may still write into out") != std::string::npos){
            mexLock();
            try{ keptAfterLostWork.push_back(out); } catch(...){}
        }
        else mxGPUDestroyGPUArray(out);
        mexErrMsgIdAndTxt(mexErrorId(err, "tiff:tiffError"),"%s",mexCounted(err).c_str());
    }
    plhs[0] = mxGPUCreateMxArrayOnGPU(out);
    mxGPUDestroyGPUArray(out);
    mexWarnNoNvcompOnce();
}
