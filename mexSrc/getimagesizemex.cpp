#include <cstdint>
#include <cstring>
#include <string>
#include "mex.h"
#include "../src/helperfunctions.h"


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
    // Check if the fileName is a char array or matlab style
    char* fileName = NULL;
    if(!mxIsClass(prhs[0], "string")){
        if(!mxIsChar(prhs[0])) mexErrMsgIdAndTxt("tiff:inputError","The first argument must be a string");
        fileName = mxArrayToUTF8String(prhs[0]);   // (paths are UTF-8 on every platform)
    }
    else{ 
        mxArray* mString[1];
        mxArray* mCharA[1];

        // Convert string to char array
        mString[0] = mxDuplicateArray(prhs[0]);
        mexCallMATLAB(1, mCharA, 1, mString, "char");
        fileName = mxArrayToUTF8String(mCharA[0]);
    }

    // Handle the tilde character in filenames on Linux/Mac
    #ifndef _WIN32
    // A leading ~ or ~name is that home folder; nothing else in the path is expanded
    std::string expandedName = expandTilde(fileName);
    fileName = &expandedName[0];
    #endif
    
    // Read the size through the library rather than calling libtiff here: a
    // direct call binds to MATLAB's own libtiff once Tiff or imread has loaded it
    TiffInfo info;
    if(getTiffInfo(fileName, info)) mexErrMsgIdAndTxt("tiff:inputError","File \"%s\" cannot be opened",fileName);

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
