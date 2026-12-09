#ifndef CPPTIFF_TIFFMEXGPU_H
#define CPPTIFF_TIFFMEXGPU_H
// For the GPU mex files (parallelReadTiffGPU, parallelWriteTiffGPU): after a call, a MATLAB warning (tiff:noNvcomp) when
// the process's GPU reads and writes have decoded or encoded zstd or deflate strips on the CPU for want of nvCOMP, once
// in a MATLAB session (the library's own line goes to stderr, which the MATLAB desktop does not show). Asks the library
// without loading anything (gpuTiffNvcompVersion with load false); the session's flag is kept in the root object's
// application data, which clear mex keeps.
#include <string>
#include "mex.h"
#include "../src/gpureadtiff.h"

// The identifier of a MATLAB error of a GPU read or write that failed because the GPU path could not run (an error that
// starts with CPPTIFF_GPU_ERROR_PREFIX, see gpureadtiff.h): the one the GPU functions have given since they came for no
// GPU MATLAB can use and GPU reads or writes not available; others keep theirs (other)
#define CPPTIFF_MEX_GPU_ERROR_ID "tiff:gpuError"
static inline const char* mexErrorId(const std::string &err, const char* other){
    return err.rfind(CPPTIFF_GPU_ERROR_PREFIX, 0) == 0 ? CPPTIFF_MEX_GPU_ERROR_ID : other;
}

static inline void mexWarnNoNvcompOnce(){
    // (once warned, or found warned, in this load of the MEX file: not asked again)
    static bool done = false;
    if(done) return;
    std::string version, why;
    if(gpuTiffNvcompVersion(version, why, false) || why.empty()) return;
    static const char* const key = "cpptiffNoNvcompWarned";
    mxArray* in[3] = {mxCreateDoubleScalar(0), mxCreateString(key), nullptr};
    mxArray* out = nullptr;
    const bool warned = mexCallMATLAB(1, &out, 2, in, "isappdata") == 0 && out && mxIsLogicalScalarTrue(out);
    if(out) mxDestroyArray(out);
    if(!warned){
        in[2] = mxCreateLogicalScalar(true);
        mexCallMATLAB(0, nullptr, 3, in, "setappdata");
        mxDestroyArray(in[2]);
    }
    mxDestroyArray(in[0]);
    mxDestroyArray(in[1]);
    done = true;
    if(warned) return;
    // (an nvCOMP loaded that lacks one function: only those strips go to the CPU)
    const char* what = why.find("does not compress zstd") != std::string::npos ? "GPU writes of zstd files compress them" :
                       why.find("does not decompress zstd") != std::string::npos ? "GPU reads of zstd files decode them" :
                       why.find("does not decompress deflate") != std::string::npos ? "GPU reads of deflate files decode them" :
                       "GPU reads and writes of zstd and deflate files decode and encode them";
    mexWarnMsgIdAndTxt("tiff:noNvcomp", "nvCOMP is not available (%s), so %s on the CPU, which can be much slower", why.c_str(), what);
}
#endif
