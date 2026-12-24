#include <cstdint>
#include <cstring>
#include <string>
#include "mex.h"
#include "tiffio.h"
#include "../src/helperfunctions.h"
#include "../src/parallelreadtiff.h"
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
    if(nrhs < 1 || nrhs > 2) mexErrMsgIdAndTxt("tiff:inputError","This function takes one or two arguments only");
    const std::string name = mexFileName(prhs[0]);
    const char* const fileName = name.c_str();

    uint8_t flipXY = 1;
    //uint8_t flipXY = 0;


    //if(nrhs > 2){
    //    flipXY = (uint8_t)*(mxGetPr(prhs[2]));
    //}


    // Everything the read needs, from one open and one walk of the directories
    // (it was four or five opens).
    TiffInfo info;
    const uint8_t bad = getTiffInfo(fileName, info);
    if(bad == 1) mexErrMsgIdAndTxt("tiff:inputError","File \"%s\" cannot be opened",fileName);
    if(bad && nrhs == 1) mexErrMsgIdAndTxt("tiff:cutShort","%s",tiffCutShort(fileName, info, "the range [1 " + std::to_string(info.z) + "]").c_str());

    uint64_t x = info.x, y = info.y, z = 1, bits = info.bits, startSlice = 0;
    const uint64_t spp = info.samples;
    if(nrhs == 1){
        z = info.z;
    }
    else mexSliceRange(prhs[1], info.z, startSlice, z);

    uint64_t samples = spp;

    // Channel-last MATLAB layout: 3D (y,x,z) grayscale, or 4D (y,x,c,z) for RGB/RGBA,
    // whether the file stores the colors interleaved (chunky) or as separate planes.
    uint64_t dim[4];
    dim[0] = y;
    dim[1] = x;
    mwSize ndim;
    if(samples > 1){ ndim = 4; dim[2] = samples; dim[3] = z; }
    else           { ndim = 3; dim[2] = z; }

    // Pick the MATLAB class from bit depth + sample format (2=signed int, 3=float, else unsigned).
    uint64_t sampleFormat = info.sampleFormat;
    mexRefuseHalf(info, fileName);
    mxClassID classID = mxUINT8_CLASS;
    if(bits == 8)       classID = (sampleFormat == 2) ? mxINT8_CLASS  : mxUINT8_CLASS;
    else if(bits == 16) classID = (sampleFormat == 2) ? mxINT16_CLASS : mxUINT16_CLASS;
    else if(bits == 32) classID = (sampleFormat == 3) ? mxSINGLE_CLASS : (sampleFormat == 2) ? mxINT32_CLASS : mxUINT32_CLASS;
    else if(bits == 64) classID = (sampleFormat == 3) ? mxDOUBLE_CLASS : (sampleFormat == 2) ? mxINT64_CLASS : mxUINT64_CLASS;
    else                mexErrMsgIdAndTxt("tiff:dataTypeError","Data type not suppported");

    plhs[0] = mxCreateNumericArray(ndim,(mwSize*)dim,classID, mxREAL);
    void* tiff = mxGetData(plhs[0]);

    // Read as the library's other callers read: readTiffParallelInfo picks the
    // reader (and reads a stack of a few large slices one slice at a time with
    // every thread, which the choice made here did not) and gives the readers
    // where the directories start, from the walk above.
    const std::vector<uint64_t> range = {startSlice, startSlice + z};
    if(!readTiffParallelInfo(fileName, info, tiff, flipXY, range)){
        // (which directory it was and what it holds, where that is why: what the library prints does not reach the
        // Command Window)
        std::string why;
        if(!readTiffRefusal(fileName, info, why, range)) why = "it is damaged or uses an unsupported layout";
        mexErrMsgIdAndTxt("tiff:tiffError","File \"%s\" could not be read: %s",fileName,mexCounted(why).c_str());
    }
}