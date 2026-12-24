#ifndef CPPTIFF_TIFFMEXARGS_H
#define CPPTIFF_TIFFMEXARGS_H
// The arguments the MEX files share, checked as they are read.
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include "mex.h"
#include "../src/helperfunctions.h"

// The values of an argument of real numbers of any class (or of logicals, where logical is true) as doubles; none when it
// is empty or anything else. A sparse array is made full first: its buffer holds its nonzero values only, and double()
// keeps it sparse, so that reading as many values as it has elements read past it.
static inline std::vector<double> mexNumbers(const mxArray* a, bool logical = false){
    std::vector<double> v;
    if(!(mxIsNumeric(a) || (logical && mxIsLogical(a))) || mxIsComplex(a) || mxIsEmpty(a)) return v;
    mxArray *full = NULL, *d = NULL, *in = const_cast<mxArray*>(a);
    if(mxIsSparse(a)){
        mexCallMATLAB(1, &full, 1, &in, "full");
        in = full;
    }
    mexCallMATLAB(1, &d, 1, &in, "double");
    v.assign(mxGetPr(d), mxGetPr(d) + mxGetNumberOfElements(d));
    mxDestroyArray(d);
    if(full) mxDestroyArray(full);
    return v;
}

// A range of slices, [first last], 1-based and inclusive, of a file of slices: two whole numbers of any numeric class,
// into the first slice (0-based) and how many. (In unsigned arithmetic a reversed range like [3 2] got through as no
// slices, which crashed the reader, and [0 2] and [5 2] wrapped around the check.)
static inline void mexSliceRange(const mxArray* a, uint64_t slices, uint64_t &start, uint64_t &z){
    const std::vector<double> r = mexNumbers(a);
    if(r.size() != 2) mexErrMsgIdAndTxt("tiff:inputError","The range must be two numbers, [first last]");
    const double first = r[0], last = r[1];
    // ((double)slices of a crafted ImageJ count near 2^64 is 2^64, which a uint64_t cannot hold)
    if(first != std::floor(first) || last != std::floor(last) || first < 1 || last < first || last > (double)slices ||
       last >= 18446744073709551616.0)
        mexErrMsgIdAndTxt("tiff:rangeOutOfBound","Range is out of bounds");
    start = (uint64_t)first - 1;
    z = (uint64_t)last - start;
}

// An error of a read that names a directory, which the library counts from 0, where MATLAB counts slices from 1
static inline std::string mexCounted(const std::string &why){
    return why.find("Directory ") == std::string::npos ? why : why + " (directories are counted from 0)";
}

// Files of 16-bit floats, which MATLAB has no array type for: they came back as uint16 arrays of the floats' bits
static inline void mexRefuseHalf(const TiffInfo &info, const char* fileName){
    if(info.bits == 16 && info.sampleFormat == 3)
        mexErrMsgIdAndTxt("tiff:dataTypeError","File \"%s\" holds 16-bit floating-point samples, which MATLAB has no array type for. "
                          "cpp-tiff's Python package reads it", fileName);
}

// A tile size: one number, or several equal ones (the tiles are square)
static inline uint64_t mexTileSize(const mxArray* a){
    const std::vector<double> t = mexNumbers(a);
    if(t.empty()) mexErrMsgIdAndTxt("tiff:inputError","The fifth argument (tile size) must be a number");
    for(size_t k = 1; k < t.size(); k++)
        if(t[k] != t[0]) mexErrMsgIdAndTxt("tiff:inputError","The tile size must be one number: tiles are square");
    if(t[0] < 0) mexErrMsgIdAndTxt("tiff:inputError","Tile size cannot be negative");
    // (NaN and Inf are not: converting them gave a tile size of any number)
    if(!(t[0] < 4294967296.0) || std::fmod(t[0], 16) != 0) mexErrMsgIdAndTxt("tiff:inputError","Tile size must be a multiple of 16");
    return (uint64_t)t[0];
}

// The rgb argument: true or false, or a number
static inline bool mexRgb(const mxArray* a){
    const std::vector<double> v = mexNumbers(a, true);
    if(v.size() != 1 || v[0] != v[0]) mexErrMsgIdAndTxt("tiff:inputError","The sixth argument (rgb) must be true or false");
    return v[0] != 0;
}

// A text argument as UTF-8: a char row (or column) or a string scalar, 'w' or "w"; anything else is an error (the mode given
// as a string or a number was a null pointer, which crashed MATLAB)
static inline std::string mexText(const mxArray* a, const char* what){
    mxArray* chars = NULL;
    if(mxIsClass(a, "string")){
        mxArray *in = const_cast<mxArray*>(a), *scalar = NULL;
        mexCallMATLAB(1, &scalar, 1, &in, "isscalar");   // (to a MEX file every string array has one element)
        const bool one = mxIsLogicalScalarTrue(scalar);
        mxDestroyArray(scalar);
        if(one){
            mexCallMATLAB(1, &chars, 1, &in, "char");   // (missing: MATLAB's own error)
            a = chars;
        }
    }
    char* c = mxIsChar(a) && (mxGetNumberOfElements(a) == 0 || (mxGetNumberOfDimensions(a) == 2 && (mxGetM(a) == 1 || mxGetN(a) == 1))) ?
              mxArrayToUTF8String(a) : NULL;
    if(!c) mexErrMsgIdAndTxt("tiff:inputError", "The %s must be text: one 'char row' or \"string\"", what);
    const std::string out = c;
    mxFree(c);
    if(chars) mxDestroyArray(chars);
    return out;
}

#define MEX_COMPLEX_REFUSED "Complex data cannot be written: pass real(data), or write the real and imaginary parts as two files"

// The mode of a write, checked before a folder is made for its file
static inline std::string mexMode(const mxArray* a){
    const std::string mode = mexText(a, "third argument (the mode)");
    if(mode != "w" && mode != "wc" && mode != "wf" && mode != "a")
        mexErrMsgIdAndTxt("tiff:inputError","mode \"%s\" is not supported. Use w, wc or a for mode type", mode.c_str());
    return mode;
}

// The file name: with a leading ~ or ~name as that home folder (nothing else in the path is expanded); not on Windows
static inline std::string mexFileName(const mxArray* a){
    const std::string name = mexText(a, "first argument (the file name)");
    if(name.empty()) mexErrMsgIdAndTxt("tiff:inputError","The first argument (the file name) is empty");
    #ifndef _WIN32
    return expandTilde(name.c_str());
    #else
    return name;
    #endif
}

#endif
