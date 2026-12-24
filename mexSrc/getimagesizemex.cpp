#include <cstdint>
#include <cstring>
#include <string>
#include "mex.h"
#include "../src/helperfunctions.h"
#include "tiffmexargs.h"


void mexFunction(int nlhs, mxArray *plhs[],
        int nrhs, const mxArray *prhs[])
{
#if defined(__APPLE__)
    // keep the mex file loaded until MATLAB exits; unloading it crashes
    // MATLAB on exit on macOS (Windows exits cleanly without this)
    if (!mexIsLocked()) {
        mexLock();
    }
#endif
    if(nrhs != 1) mexErrMsgIdAndTxt("tiff:inputError","This function requires one argument only");
    const std::string name = mexFileName(prhs[0]);
    const char* const fileName = name.c_str();

    // Read the size through the library rather than calling libtiff here: a
    // direct call binds to MATLAB's own libtiff once Tiff or imread has loaded it
    TiffInfo info;
    const uint8_t bad = getTiffInfo(fileName, info);
    if(bad == 1) mexErrMsgIdAndTxt("tiff:inputError","File \"%s\" cannot be opened",fileName);
    // A file whose list of directories breaks off is an error, unless the caller asks with a second output whether it is
    // whole: then the size is that of the slices that can be read
    if(nlhs > 1) plhs[1] = mxCreateLogicalScalar(!bad);
    else if(bad) mexErrMsgIdAndTxt("tiff:cutShort","%s [sz, whole] = getImageSizeMex(...) gives their size.",tiffCutShort(fileName, info).c_str());

    const uint64_t x = info.x, y = info.y;
    // The slices parallelReadTiff reads: an ImageJ stack's (one uncompressed, untiled, chunky directory followed
    // by every slice), the directories otherwise (a tiled one with an ImageJ description reported its images= count)
    const uint64_t z = info.z;

    // Report channels as a 4th element only for RGB/RGBA, so grayscale callers
    // that expect [y x z] are unaffected.
    const uint64_t samples = info.samples;
    if(samples > 1){
        plhs[0] = mxCreateNumericMatrix(1,4,mxDOUBLE_CLASS, mxREAL);
        double* dims = (double*)mxGetPr(plhs[0]);
        dims[0] = y;
        dims[1] = x;
        dims[2] = z;
        dims[3] = samples;
    }
    else{
        plhs[0] = mxCreateNumericMatrix(1,3,mxDOUBLE_CLASS, mxREAL);
        double* dims = (double*)mxGetPr(plhs[0]);
        dims[0] = y;
        dims[1] = x;
        dims[2] = z;
    }

}
