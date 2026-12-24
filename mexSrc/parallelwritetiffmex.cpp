#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>
#include "mex.h"
#include "tiffio.h"
#include "../src/helperfunctions.h"
#include "../src/parallelwritetiff.h"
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
    if(nrhs < 2) mexErrMsgIdAndTxt("tiff:inputError","This function requires at least 2 arguments");

    const std::string name = mexFileName(prhs[0]);
    const char* const fileName = name.c_str();
    // (a sparse array's buffer holds its nonzero values only: written as rows x columns values, the file got what followed
    // them in MATLAB's memory)
    if(mxIsSparse(prhs[1])) mexErrMsgIdAndTxt("tiff:dataTypeError","Sparse data cannot be written: pass full(data)");
    // (only its real part was written. Also where every imaginary part is 0)
    if(mxIsComplex(prhs[1])) mexErrMsgIdAndTxt("tiff:dataTypeError",MEX_COMPLEX_REFUSED);
    if(mxIsEmpty(prhs[1])) mexErrMsgIdAndTxt("tiff:inputError","All input data axes must be of at least size 1");

    std::string compression = "lzw";
    if(nrhs >= 4){
        compression = mexText(prhs[3], "fourth argument (the compression)");
        // In any case. Other names were written as LZW without an error.
        for(char& ch : compression) ch = (char)tolower((unsigned char)ch);
        if(compression != "lzw" && compression != "zstd" && compression != "none" && !compression.empty())
            mexErrMsgIdAndTxt("tiff:inputError","The compression must be 'lzw', 'zstd' or 'none'");
    }

    // Optional fifth argument: tile size (0/omitted = striped, the default).
    uint64_t tileSize = 0;
    if(nrhs >= 5) tileSize = mexTileSize(prhs[4]);

    // Optional sixth argument: true writes 3D (y, x, c) data as one RGB (c = 3)
    // or RGBA (c = 4) image instead of c grayscale slices. 4D (y, x, c, z) data
    // is always color.
    bool rgb = false;
    if(nrhs >= 6) rgb = mexRgb(prhs[5]);

    const std::string mode = nrhs > 2 ? mexMode(prhs[2]) : "w";
    int nDims = (int) mxGetNumberOfDimensions(prhs[1]);
    if(nDims < 2 || nDims > 4) mexErrMsgIdAndTxt("tiff:inputError","Data must be 2D, 3D, or 4D (y, x, c, z) color");
    uint64_t* dims = (uint64_t*) mxGetDimensions(prhs[1]);


    uint64_t x = dims[1], y = dims[0], bits = 0, startSlice = 0;

    // mxGetDimensions returns exactly nDims entries, so reading dims[2] for a 2D
    // image is out of bounds -- MATLAB does not pad the array with a trailing 0.
    uint64_t z = (nDims > 2) ? dims[2] : 1;
    uint64_t samples = 1;
    if(nDims == 4 || rgb){
        if(nDims < 3) mexErrMsgIdAndTxt("tiff:inputError","RGB data must be (y, x, c) or (y, x, c, z)");
        samples = dims[2];
        z = (nDims > 3) ? dims[3] : 1;
        if(samples != 3 && samples != 4)
            mexErrMsgIdAndTxt("tiff:inputError","Color data must have 3 (RGB) or 4 (RGBA) samples in its third dimension");
    }
    if(!z){
        z = 1;
    }

    mxClassID mDType = mxGetClassID(prhs[1]);
    uint16_t sampleFormat = SAMPLEFORMAT_UINT;
    if(mDType == mxUINT8_CLASS){        bits = 8;  sampleFormat = SAMPLEFORMAT_UINT; }
    else if(mDType == mxINT8_CLASS){    bits = 8;  sampleFormat = SAMPLEFORMAT_INT; }
    else if(mDType == mxUINT16_CLASS){  bits = 16; sampleFormat = SAMPLEFORMAT_UINT; }
    else if(mDType == mxINT16_CLASS){   bits = 16; sampleFormat = SAMPLEFORMAT_INT; }
    else if(mDType == mxUINT32_CLASS){  bits = 32; sampleFormat = SAMPLEFORMAT_UINT; }
    else if(mDType == mxINT32_CLASS){   bits = 32; sampleFormat = SAMPLEFORMAT_INT; }
    else if(mDType == mxSINGLE_CLASS){  bits = 32; sampleFormat = SAMPLEFORMAT_IEEEFP; }
    else if(mDType == mxUINT64_CLASS){  bits = 64; sampleFormat = SAMPLEFORMAT_UINT; }
    else if(mDType == mxINT64_CLASS){   bits = 64; sampleFormat = SAMPLEFORMAT_INT; }
    else if(mDType == mxDOUBLE_CLASS){  bits = 64; sampleFormat = SAMPLEFORMAT_IEEEFP; }
    else{
        mexErrMsgIdAndTxt("tiff:dataTypeError","Data type not suppported");
    }

    // Check if folder exists, if not then make it (recursive if needed), once nothing above refused the arguments
    char* folderName = strdup(fileName);
    char* lastSlash = strrchr(folderName, '/');
    #ifdef _WIN32
    // Either separator, whichever comes last (a path named with / found no folder)
    char* lastBackslash = strrchr(folderName, '\\');
    if(lastBackslash && (!lastSlash || lastBackslash > lastSlash)) lastSlash = lastBackslash;
    #endif
    if(lastSlash){
        *lastSlash = '\0';
        mkdirRecursive(folderName);   // (which does nothing when the folder exists)
    }
    free(folderName);

    // 0 lets the writer choose the rows per strip from the image size.
    uint64_t stripSize = 0;
    void* data = mxGetData(prhs[1]);
    std::string why;   // (what the library prints does not reach the Command Window)
    uint8_t err = writeTiffParallelWrapper(x,y,z,fileName,data,bits,startSlice,stripSize,mode.c_str(),true,compression,sampleFormat,tileSize,samples,why);

    if(err) mexErrMsgIdAndTxt("tiff:tiffError","An Error occured within the write function%s%s",why.empty() ? "" : ": ",why.c_str());
}
