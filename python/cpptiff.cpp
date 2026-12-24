#include <atomic>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#if defined(__linux__) && defined(__GLIBCXX__)
#include <cxxabi.h>
#include <unistd.h>
#endif
#include <sys/stat.h>
#include <sys/types.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"
#include "helperfunctions.h"
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
// (GilReleased, in place of pybind11::gil_scoped_release everywhere here: with that, a daemon thread in a call as Python ended
// ended the process)
#define GILRELEASE_NAMESPACE cpptiff_gil
#include "gilrelease.h"
using cpptiff_gil::GilReleased;
#include "lender.h"

// Rethrows glibc's forced unwinding (pthread_cancel, pthread_exit) ahead of a catch(...), which must not swallow it
#if defined(__linux__) && defined(__GLIBCXX__)
#define CPPTIFF_RETHROW_FORCED_UNWIND catch(abi::__forced_unwind&){ throw; }
#else
#define CPPTIFF_RETHROW_FORCED_UNWIND
#endif

// Runs f, which runs Python code: that lets go of the GIL now and then and takes it back. Where Python ends the thread as it asks
// (see gilrelease.h), the unwinding stops here and the thread sleeps, as GilReleased's do: going on, it would give back
// references without the GIL. (Not called from inside a handler, see gilrelease.h; f holds no Python object of its own as it
// calls into Python: the unwinding comes to that before it comes here)
template<class F> static void orSleepAsPythonEnds(const F &f){
#if defined(__linux__) && defined(__GLIBCXX__)
    try{ f(); }
    catch(abi::__forced_unwind&){ for(;;) pause(); }
#else
    f();
#endif
}

// A data type's text, such as uint16 (NumPy 2 makes it with Python code)
static std::string dtypeText(const pybind11::dtype &dt){
    PyObject* text = nullptr;
    orSleepAsPythonEnds([&]{ text = PyObject_Str(dt.ptr()); });
    if(!text) throw pybind11::error_already_set();
    return pybind11::reinterpret_steal<pybind11::str>(text).cast<std::string>();
}

// The NumPy data type of a file's samples, its name and itself: bits and sample
// format (2 signed integers, 3 floats, otherwise unsigned integers). 16-bit
// floats are float16: they were read back as uint16.
static std::string numpyName(const uint64_t bits, const uint64_t fmt){
    return (fmt == 3 && bits >= 16 ? "float" : fmt == 2 ? "int" : "uint") + std::to_string(bits);
}
static pybind11::dtype numpyDtype(const uint64_t bits, const uint64_t fmt){ return pybind11::dtype(numpyName(bits, fmt)); }

// A NumPy array over the reader's buffer, which it frees. Row-major data, (z, y,
// x[, c]), is shaped (x, y, z[, c]) for the wrapper to transpose; MATLAB's
// column-major layout (fortran) is returned as it is, (y, x[, c], z).
static pybind11::array wrapBuffer(void* data, const pybind11::dtype& dt, const uint64_t y, const uint64_t x,
                                  const uint64_t z, const uint64_t samples, const bool fortran){
    const pybind11::capsule owner(data, [](void* p){ free(p); });
    const ssize_t e = dt.itemsize(), Y = (ssize_t)y, X = (ssize_t)x, Z = (ssize_t)z, C = (ssize_t)samples;
    std::vector<ssize_t> shape, strides;
    if(fortran){
        shape = {Y, X};
        strides = {e, Y*e};
        if(samples > 1){ shape.push_back(C); strides.push_back(Y*X*e); }
        shape.push_back(Z);
        strides.push_back(Y*X*C*e);
    }
    else if(samples > 1){
        shape = {X, Y, Z, C};
        strides = {C*e, X*C*e, X*Y*C*e, e};
    }
    else{
        shape = {X, Y, Z};
        strides = {e, X*e, X*Y*e};
    }
    return pybind11::array(dt, shape, strides, data, owner);
}

// Raises an error of type (raiseRuntimeError: a RuntimeError), with an attribute name of that value, of text err, which may hold a file name that is not UTF-8 (a bytes path on Linux or macOS):
// decoded with surrogateescape, as os.fsdecode decodes such names, so that its words are kept (thrown as a
// std::runtime_error, pybind11 failed to decode it, and the error became a UnicodeDecodeError without them: a GPU
// write's "its work may still read the data" was lost, and the wrapper did not keep the data)
[[noreturn]] static void raiseError(PyObject* type, const std::string &err, const char* name = nullptr, const uint64_t value = 0){
    PyObject* m = PyUnicode_DecodeUTF8(err.data(), (Py_ssize_t)err.size(), "surrogateescape");
    if(!m){
        PyErr_Clear();
        m = PyUnicode_DecodeLatin1(err.data(), (Py_ssize_t)err.size(), nullptr);
    }
    if(!m) throw pybind11::error_already_set();
    PyObject* e = PyObject_CallFunctionObjArgs(type, m, nullptr);
    Py_DECREF(m);
    if(e && name){
        PyObject* v = PyLong_FromUnsignedLongLong(value);
        if(!v || PyObject_SetAttrString(e, name, v)) PyErr_Clear();
        Py_XDECREF(v);
    }
    if(e) PyErr_SetObject(type, e);
    Py_XDECREF(e);
    throw pybind11::error_already_set();
}

[[noreturn]] static void raiseRuntimeError(const std::string &err){ raiseError(PyExc_RuntimeError, err); }

// cpptiff.CutShortError (made as the module loads)
static PyObject* cutShortError = nullptr;

// A file's metadata, from one open and one walk of its directories, without the GIL. whole: the call is for every slice,
// so that a file whose list of directories breaks off raises CutShortError, slices the number that can be read.
// infos: the files the call has looked at already.
static void openInfo(const std::string &fileName, TiffInfo &tinfo, const bool whole, TiffInfos &infos){
    uint8_t bad = 0;
    {
        GilReleased release;
        bad = infos.get(fileName, tinfo);
    }
    if(bad == 1) raiseRuntimeError("Could not open \"" + fileName + "\" as a TIFF");
    if(bad && (whole || !tinfo.z))
        raiseError(cutShortError, tiffCutShort(fileName, tinfo, "z_range=(0, " + std::to_string(tinfo.z) + ")"), "slices", tinfo.z);
}
static void openInfo(const std::string &fileName, TiffInfo &tinfo, const bool whole){
    TiffInfos infos;
    openInfo(fileName, tinfo, whole, infos);
}

// A GPU read's or write's bookkeeping, done here while the GIL is held, with no Python bytecode between it and the
// binding's return or raise (a KeyboardInterrupt that came while the call ran, the GIL released, is raised at the first
// bytecode after it: when the binding raises, that is the wrapper's handler's first, which then never runs). book: the
// tuple the wrapper passes, (outcome, keep, kept, calls): outcome a list of one item, None until the library is called,
// False from then until its outcome is stored (unknown: the wrapper keeps), then True (it worked) or its error's text
// (a list of three items: also the call's needed and used, see GpuTiffScratch, set as the call ends, before its outcome;
// of four: also its startShort, or for a read told to say where it is short, the seconds until it said so;
// of five: also what became of its question to its lender, see PyLender::outcome);
// keep the objects its GPU work may use; kept the wrapper's _kept_after_lost_work, to which keep is added when the error
// says that work may still run; calls the wrapper's _in_gpu_calls, from which the call's entry (keyed by id(outcome))
// is removed once that is settled, and when the binding's own checks refuse the call before the library runs.
struct GpuBook {
    PyObject *outcome = nullptr, *keep = nullptr, *kept = nullptr, *calls = nullptr;
    explicit GpuBook(const pybind11::tuple &book){
        if(book.size() != 4) throw pybind11::value_error("book must be (outcome, keep, kept, calls)");
        outcome = book[0].ptr(); keep = book[1].ptr(); kept = book[2].ptr(); calls = book[3].ptr();
        if(!PyList_Check(outcome) || (PyList_Size(outcome) != 1 && PyList_Size(outcome) != 3 && PyList_Size(outcome) != 4 && PyList_Size(outcome) != 5) ||
           !PyList_Check(keep) || !PyList_Check(kept) || !PyDict_Check(calls))
            throw pybind11::value_error("book must be (a list of one, three, four or five items, a list, a list, a dict)");
    }
    // The call's entry removed (a missing one, or a failure, ignored), any error being raised kept as it is
    void leave() const {
        PyObject *t, *v, *tb;
        PyErr_Fetch(&t, &v, &tb);
        PyObject* key = PyLong_FromVoidPtr(outcome);   // (id(outcome) in CPython)
        if(!key || PyDict_DelItem(calls, key)) PyErr_Clear();
        Py_XDECREF(key);
        PyErr_Restore(t, v, tb);
    }
    // The library is about to run: the outcome unknown (False) until end
    void started() const {
        Py_INCREF(Py_False);
        PyList_SetItem(outcome, 0, Py_False);   // (steals the reference; the list has its one item, so this cannot fail)
    }
    // What became of a read's question to its lender (PyLender::outcome), in an outcome of five items: before end
    void asked(const pybind11::tuple &t) const {
        if(PyList_Size(outcome) == 5) PyList_SetItem(outcome, 4, pybind11::object(t).release().ptr());   // (steals the reference)
    }
    // The end of the library's call: its needed and used stored (an outcome of three items; a failure to make one is
    // cleared and the item left as it was), its outcome stored, keep added to kept when the error contains phrase (its
    // work may still run), the entry removed, and the RuntimeError raised. lost: the text of an exception that left the
    // library's call, which it does not throw (made without allocating), in place of err. A failure here (no memory for
    // the text, say) leaves the outcome False and the entry in place: the wrapper keeps the objects.
    void end(const uint8_t bad, const std::string &err, const char* lost, const char* phrase, const uint64_t needed = 0,
             const uint64_t used = 0, const bool startShort = false, const double shortIn = 0) const {
        if(PyList_Size(outcome) >= 3)
            for(int i = 0; i < 2; i++){
                PyObject* v = PyLong_FromUnsignedLongLong(i ? used : needed);
                if(!v){ PyErr_Clear(); continue; }
                PyList_SetItem(outcome, 1 + i, v);   // (steals the reference)
            }
        // (an outcome of four items: also whether the call did its codec work on the CPU for want of GPU memory for
        // nvCOMP's start, GpuTiffScratch::startShort; shortIn, not 0: the seconds the call took to say isShort,
        // without those for its pinned buffers, which the call that follows needs, lent a block or not)
        if(PyList_Size(outcome) >= 4){
            PyObject* v = shortIn > 0 ? PyFloat_FromDouble(shortIn) : nullptr;
            if(!v){
                PyErr_Clear();
                v = startShort || shortIn > 0 ? Py_True : Py_False;
                Py_INCREF(v);
            }
            PyList_SetItem(outcome, 3, v);   // (steals the reference)
        }
        if(!bad && !lost){
            Py_INCREF(Py_True);
            PyList_SetItem(outcome, 0, Py_True);
            leave();
            return;
        }
        const char* text = lost ? lost : err.data();
        const Py_ssize_t size = lost ? (Py_ssize_t)std::strlen(lost) : (Py_ssize_t)err.size();
        const bool mayRun = lost || err.find(phrase) != std::string::npos;
        PyObject* m = PyUnicode_DecodeUTF8(text, size, "surrogateescape");
        if(!m){
            PyErr_Clear();
            m = PyUnicode_DecodeLatin1(text, size, nullptr);
        }
        if(!m) throw pybind11::error_already_set();
        if(mayRun && PyList_SetSlice(kept, PY_SSIZE_T_MAX, PY_SSIZE_T_MAX, keep)){
            Py_DECREF(m);
            throw pybind11::error_already_set();
        }
        Py_INCREF(m);
        PyList_SetItem(outcome, 0, m);   // (steals the reference just taken)
        leave();
        PyErr_SetObject(PyExc_RuntimeError, m);
        Py_DECREF(m);
        throw pybind11::error_already_set();
    }
};

static std::string shapeText(const std::vector<uint64_t>& shape){
    std::string text;
    for(size_t d = 0; d < shape.size(); d++) text += (d ? ", " : "") + std::to_string(shape[d]);
    return "(" + text + (shape.size() == 1 ? ",)" : ")");
}

// A call's threads (numThreads; 0 for the calling thread's default:
// OMP_NUM_THREADS, or every CPU), set for the calling thread for the whole
// call and then restored.
struct CallThreads {
    int prev = 0;
    explicit CallThreads(const int64_t numThreads){
        if(numThreads > 0){
            prev = callThreads();
            setCallThreads((int)numThreads);
        }
    }
    ~CallThreads(){
        if(prev > 0) setCallThreads(prev);
    }
};

// The GIL is released while the file is opened and read, so other Python
// threads run, and read other files, meanwhile. The file's metadata comes from
// one open and one walk of its directories: the separate getImageSize,
// isImageJIm, getDataType, getSamplesPerPixel and getSampleFormat calls opened
// it six times and walked its directories once more than the read itself, so
// small images now read 1.3-1.5x faster and 2000 slices of 64 x 64 1.6x.
// order "F" reads into MATLAB's column-major layout, (y, x[, c], z), as
// parallelReadTiff does: the reader fills it as it decodes, while a copy from
// (z, y, x) took longer than the whole read.
pybind11::array pybind11_read_tiff(const std::string& fileName, const std::vector<uint64_t> &zRange = {},
                                   const int64_t numThreads = 0, const pybind11::object &out = pybind11::none(),
                                   const std::string &order = "C"){
    if(numThreads < 0) throw pybind11::value_error("num_threads must be at least 1");
    if(order != "C" && order != "F") throw pybind11::value_error("order must be 'C' or 'F', not '" + order + "'");
    const bool fortran = order == "F";
    const CallThreads threads(numThreads);
    TiffInfo tinfo;
    openInfo(fileName, tinfo, zRange.empty());

    // The slices: all of them, one (zRange {s}), or [start, end). Slices past
    // the end failed with "the file is damaged" and printed the readers' errors.
    uint64_t z = tinfo.z;
    if(zRange.size()){
        if(zRange.size() > 2)
            throw pybind11::value_error("z_range is one slice or [start, end), not " + std::to_string(zRange.size()) + " numbers");
        const uint64_t end = zRange.size() == 2 ? zRange[1] : zRange[0] + 1;
        const std::string given = zRange.size() == 2 ? "[" + std::to_string(zRange[0]) + ", " + std::to_string(zRange[1]) + "]"
                                                     : std::to_string(zRange[0]);
        if(zRange[0] >= end) throw pybind11::value_error("z_range " + given + " is empty: its start must be less than its end");
        if(end > tinfo.z)
            throw pybind11::index_error("z_range " + given + " is out of bounds: \"" + fileName + "\" has " + std::to_string(tinfo.z) +
                                        (tinfo.z == 1 ? " slice (0)" : " slices (0 to " + std::to_string(tinfo.z - 1) + ")"));
        z = end - zRange[0];
    }
    const uint64_t y = tinfo.y, x = tinfo.x, bits = tinfo.bits, samples = tinfo.samples, fmt = tinfo.sampleFormat;
    const std::string readError = "Failed to read \"" + fileName + "\": the file is damaged or uses an unsupported layout, such as samples that are not 8, 16, 32 or 64 bits";
    if(bits != 8 && bits != 16 && bits != 32 && bits != 64) raiseRuntimeError(readError);
    // (which directory it was and what it holds, where that is why)
    auto raiseReadError = [&]{
        std::string why;
        {
            GilReleased release;
            readTiffRefusal(fileName.c_str(), tinfo, why, zRange);
        }
        raiseRuntimeError(why.empty() ? readError : "Failed to read \"" + fileName + "\": " + why);
    };
    const pybind11::dtype dt = numpyDtype(bits, fmt);

    // Into the caller's array (out): the shape read_tiff returns, with or
    // without a z axis of 1 for one slice -- (z, y, x[, c]) C-contiguous, or for
    // order F (y, x[, c], z) F-contiguous -- the file's data type, and
    // writeable. It is returned as it is.
    if(!out.is_none()){
        if(!pybind11::isinstance<pybind11::array>(out)) throw pybind11::type_error("out must be a NumPy array");
        pybind11::array a = out.cast<pybind11::array>();
        if(!a.dtype().equal(dt)){
            throw pybind11::value_error("out has data type " + dtypeText(a.dtype()) +
                                        ", not the file's " + dtypeText(dt));
        }
        // Both layouts' shapes, without and with the z axis of a single slice
        std::vector<uint64_t> cShape = {z, y, x}, fShape = {y, x};
        if(samples > 1){ cShape.push_back(samples); fShape.push_back(samples); }
        fShape.push_back(z);
        const std::vector<uint64_t> cOne(cShape.begin() + 1, cShape.end()), fOne(fShape.begin(), fShape.end() - 1);
        const std::vector<uint64_t>& want = fortran ? fShape : cShape;
        const std::vector<uint64_t>& wantOne = fortran ? fOne : cOne;
        std::vector<uint64_t> have(a.ndim());
        for(ssize_t d = 0; d < a.ndim(); d++) have[d] = (uint64_t)a.shape(d);
        const pybind11::object flags = a.attr("flags");
        const bool cContiguous = flags.attr("c_contiguous").cast<bool>(), fContiguous = flags.attr("f_contiguous").cast<bool>();
        if(have != want && !(z == 1 && have == wantOne)){
            std::string text = "out must have the shape read_tiff returns, " + shapeText(want);
            // (an array in the other layout most likely meant the other order)
            const std::vector<uint64_t>& other = fortran ? cShape : fShape;
            const std::vector<uint64_t>& otherOne = fortran ? cOne : fOne;
            if((have == other || (z == 1 && have == otherOne)) && (fortran ? cContiguous : fContiguous))
                text += fortran ? ": a (z, y, x) C-contiguous out reads with order='C'"
                                : ": a (y, x, z) F-contiguous out, MATLAB's layout, reads with order='F'";
            throw pybind11::value_error(text);
        }
        if(!flags.attr("writeable").cast<bool>()) throw pybind11::value_error("out must be writeable");
        if(fortran && !fContiguous) throw pybind11::value_error("out must be F-contiguous for order='F'");
        if(!fortran && !cContiguous) throw pybind11::value_error("out must be C-contiguous (or pass order='F' for a (y, x, z) F-contiguous out)");
        void* ptr = a.mutable_data();
        void* data = NULL;
        {
            GilReleased release;
            data = readTiffParallelInfo(fileName.c_str(), tinfo, ptr, fortran ? 1 : 0, zRange);
        }
        if(!data) raiseReadError();
        return a;
    }

    void* data = NULL;
    {
        GilReleased release;
        data = readTiffParallelInfo(fileName.c_str(), tinfo, NULL, fortran ? 1 : 0, zRange);
    }
    if(!data) raiseReadError();
    return wrapBuffer(data, dt, y, x, z, samples, fortran);
}

// The GIL is released while the file is written, so other Python threads run
// meanwhile.
void pybind11_write_tiff(const std::string &fileName, const pybind11::array &data, const bool transpose = false, const std::string &compression = "lzw", const uint64_t tile = 0,
                         const int64_t numThreads = 0) {
    if(numThreads < 0) raiseRuntimeError("num_threads must be at least 1");
    const CallThreads threads(numThreads);
    // Determine the dtype based on the NumPy array type
    pybind11::buffer_info info = data.request();

    // Map the NumPy dtype to (bit depth, TIFF sample format) by kind + width. Using the
    // dtype kind avoids the long/long-long format-string ambiguity that breaks 64-bit matching.
    char kind = data.dtype().kind();   // 'u' = unsigned int, 'i' = signed int, 'f' = float
    uint64_t dtype = (uint64_t)(info.itemsize * 8);
    uint16_t sampleFormat = 1;
    if (kind == 'i') sampleFormat = 2;
    else if (kind == 'f') sampleFormat = 3;
    if ((kind != 'u' && kind != 'i' && kind != 'f') || (dtype != 8 && dtype != 16 && dtype != 32 && dtype != 64) ||
        (kind == 'f' && dtype == 8))
        throw pybind11::type_error("data type " + dtypeText(data.dtype()) + " cannot be written: "
                                   "use integers of 8, 16, 32 or 64 bits, or floats of 16, 32 or 64 bits");
    // The bytes are written as they are, so data in the other byte order was
    // written with every value wrong (write_tiff converts it).
    if (!data.dtype().attr("isnative").cast<bool>())
        throw pybind11::value_error("data must be in this machine's byte order");

    // Get the dimensions of the array: (x, y[, z[, c]]), the wrapper's view of
    // row-major (z, y, x[, c]) data. A 2D array only has two entries in shape,
    // so reading shape[2] unconditionally is out of bounds -- it fed a garbage z
    // to the writer (seen producing a 247 MB file for a 24x40 image).
    if (info.ndim < 2 || info.ndim > 4)
        raiseRuntimeError("data must be 2D, 3D, or 4D color data");
    uint64_t dims[4] = {static_cast<uint64_t>(info.shape[0]),
                        static_cast<uint64_t>(info.shape[1]),
                        info.ndim > 2 ? static_cast<uint64_t>(info.shape[2]) : 1,
                        info.ndim > 3 ? static_cast<uint64_t>(info.shape[3]) : 1};
    if (dims[3] != 1 && dims[3] != 3 && dims[3] != 4)
        raiseRuntimeError("color data must have 3 (RGB) or 4 (RGBA) samples");
    // An empty array was written as one slice read from past its end (the
    // library turns z = 0 into one slice).
    for (ssize_t d = 0; d < info.ndim; d++)
        if (info.shape[d] == 0) throw pybind11::value_error("cannot write an empty array: a TIFF image has at least one pixel");
    // The writer reads the memory directly, ignoring strides, so the array must
    // be laid out as the wrapper passes it: (x, y[, z[, c]]) over row-major (z,
    // y, x[, c]) data, or with transpose over MATLAB's column-major (y, x[, c],
    // z) data. (Axes of length 1 can have any stride.)
    {
        const ssize_t e = info.itemsize, X = (ssize_t)dims[0], Y = (ssize_t)dims[1], C = (ssize_t)dims[3];
        const ssize_t want[4] = {transpose ? Y*e : C*e, transpose ? e : X*C*e, X*Y*C*e, transpose ? X*Y*e : e};
        for (ssize_t d = 0; d < info.ndim; d++)
            if (info.shape[d] > 1 && info.strides[d] != want[d])
                throw pybind11::value_error("data is not laid out as the writer reads it: write it with write_tiff");
    }

    // Call the function to write the data to a TIFF file. The library prints
    // why a write failed; without this check Python never heard about it.
    uint8_t err = 0;
    {
        GilReleased release;
        err = writeTiffParallelHelper(fileName.c_str(), info.ptr, dtype, "w", dims[0], dims[1], dims[2], 0, transpose, compression, sampleFormat, tile, dims[3]);
    }
    if(err) raiseRuntimeError("Failed to write \"" + fileName + "\"");
}

// The shape read_tiff returns for the whole file, (z, y, x[, c]). z is an ImageJ
// stack's slices, which read_tiff reads: it was the stack's one directory.
pybind11::tuple pybind11_get_image_shape(const std::string& fileName){
    TiffInfo tinfo;
    openInfo(fileName, tinfo, true);
    const uint64_t samples = tinfo.samples, z = tinfo.z, y = tinfo.y, x = tinfo.x;
	if(samples > 1) return pybind11::make_tuple(z, y, x, samples);
	return pybind11::make_tuple(z, y, x);
}


// The slices z_range picks of a file: (start, count); throws as pybind11_read_tiff does for a bad range
static std::pair<uint64_t, uint64_t> sliceRange(const std::string &fileName, const TiffInfo &tinfo, const std::vector<uint64_t> &zRange){
    if(!zRange.size()) return {0, tinfo.z};
    if(zRange.size() > 2)
        throw pybind11::value_error("z_range is one slice or [start, end), not " + std::to_string(zRange.size()) + " numbers");
    const uint64_t end = zRange.size() == 2 ? zRange[1] : zRange[0] + 1;
    const std::string given = zRange.size() == 2 ? "[" + std::to_string(zRange[0]) + ", " + std::to_string(zRange[1]) + "]"
                                                 : std::to_string(zRange[0]);
    if(zRange[0] >= end) throw pybind11::value_error("z_range " + given + " is empty: its start must be less than its end");
    if(end > tinfo.z)
        throw pybind11::index_error("z_range " + given + " is out of bounds: \"" + fileName + "\" has " + std::to_string(tinfo.z) +
                                    (tinfo.z == 1 ? " slice (0)" : " slices (0 to " + std::to_string(tinfo.z - 1) + ")"));
    return {zRange[0], end - zRange[0]};
}

// What read_tiff returns for a file's slices, for new GPU arrays: (shape, NumPy data type name), the shape in
// order's layout without the z axis of a single slice, as read_tiff gives NumPy arrays. infos: the call's, for a batch
pybind11::tuple pybind11_read_shape(const std::string &fileName, const std::vector<uint64_t> &zRange, const std::string &order, TiffInfos &infos){
    TiffInfo tinfo;
    openInfo(fileName, tinfo, zRange.empty(), infos);
    const uint64_t z = sliceRange(fileName, tinfo, zRange).second;
    if(tinfo.bits != 8 && tinfo.bits != 16 && tinfo.bits != 32 && tinfo.bits != 64)
        raiseRuntimeError("\"" + fileName + "\" has " + std::to_string(tinfo.bits) + "-bit samples, which cannot be read");
    // (an ImageJ stack whose slices cannot all be in the file, as a damaged images= count claims: the reader's error,
    // before an array of that size is made for it, which failed for want of GPU memory instead)
    if(tinfo.imageJ){
        const uint64_t end = sliceRange(fileName, tinfo, zRange).first + z;
        auto times = [](uint64_t a, uint64_t b, uint64_t &r){
            if(a && b > ~uint64_t(0)/a) return false;
            r = a*b;
            return true;
        };
        uint64_t need = 0, size = 0;
        bool sized = false;
#ifdef _WIN32
        // (the name is UTF-8: as wide characters for the file system)
        const int n = MultiByteToWideChar(CP_UTF8, 0, fileName.c_str(), -1, nullptr, 0);
        if(n > 0){
            std::wstring w((size_t)n, L'\0');
            struct _stat64 st;
            if(MultiByteToWideChar(CP_UTF8, 0, fileName.c_str(), -1, &w[0], n) > 0 && !_wstat64(w.c_str(), &st)){ size = (uint64_t)st.st_size; sized = true; }
        }
#else
        struct stat st;
        if(!stat(fileName.c_str(), &st)){ size = (uint64_t)st.st_size; sized = true; }
#endif
        if(!times(tinfo.x, tinfo.y, need) || !times(need, tinfo.samples*(tinfo.bits/8), need) || !times(need, end, need) ||
           (sized && need > size))
            raiseRuntimeError("File \"" + fileName + "\" ends before its image data does");
    }
    std::vector<uint64_t> shape;
    if(order == "F"){
        shape = {tinfo.y, tinfo.x};
        if(tinfo.samples > 1) shape.push_back(tinfo.samples);
        if(z > 1) shape.push_back(z);
    }
    else{
        if(z > 1) shape.push_back(z);
        shape.insert(shape.end(), {tinfo.y, tinfo.x});
        if(tinfo.samples > 1) shape.push_back(tinfo.samples);
    }
    return pybind11::make_tuple(shape, numpyName(tinfo.bits, tinfo.sampleFormat));
}

// The answer -1 of a lender's lend (lender.h) with how many bytes the piece has that would serve once the strips are read (Unread's pieces[0].bytes, see
// GpuTiffScratch): lend says so with pybind11_gpu_would_serve before it returns, on the thread that it runs on. 0, as with nothing said: the library
// neither reads nor asks again. (lender.h, one file with cpp-zarr's, has no such answer. The state of the call is not looked at here: the read
// may have gone on without this thread, and ended)
static uint64_t &wouldServe(){ static thread_local uint64_t bytes = 0; return bytes; }
static void alsoTells(GpuTiffScratch::Lender* l){
    typedef uint64_t (*Lend)(void*, const GpuTiffScratch::Need*, GpuTiffScratch::Piece*);
    // (the same function for every read)
    static std::atomic<Lend> theirs{nullptr};
    if(!l) return;
    theirs = l->lend;
    l->lend = [](void* self, const GpuTiffScratch::Need* need, GpuTiffScratch::Piece* pieces) -> uint64_t {
        wouldServe() = pieces[0].bytes = 0;
        const uint64_t k = theirs.load()(self, need, pieces);
        if(!k && wouldServe()) pieces[0].bytes = wouldServe();
        return k;
    };
}

// Reads into GPU memory: requests of (file name, z range, device pointer, the memory's NumPy type string,
// its shape), all in order's layout (C: (z, y, x[, c]); F: MATLAB's (y, x[, c], z)), with the GPU work on
// stream (a CUDA stream handle, 0 for the default stream); each request's memory checked against its
// file as out= is for read_tiff. The GIL is released while the files are read. book: see GpuBook. lend: -1 no
// GpuTiffScratch, 0 or 1 one with keep false or true, of scratchBytes bytes at scratchPtr (0: none), and 4 more (4 or 5)
// where the caller's allocators cache nothing on that GPU (GpuTiffScratch::nothingCached), 8 more where they made the block of
// the device's free memory (fromDevice), 16 to be told where the read is short (askShort), 32 more where its parts are planned
// for the block (fillBlock), 64 more to have the library's own GPU buffers freed (letGo); its needed and used (its least, where the read is short) go to the
// outcome's items 1 and 2, and its startShort, or how long it took to say isShort, to item 3 (an outcome of four items).
// lender, box: who may lend the read memory in the middle of the call, see lender.h; None: nobody
void pybind11_read_tiff_gpu(const std::vector<std::tuple<std::string, std::vector<uint64_t>, uint64_t, std::string, std::vector<uint64_t>>> &requests,
                            const std::string &order, const int64_t numThreads, const uint64_t stream, const pybind11::tuple &book,
                            const int lend = -1, const uint64_t scratchPtr = 0, const uint64_t scratchBytes = 0,
                            const pybind11::object &lender = pybind11::none(), const pybind11::object &box = pybind11::none()){
    const GpuBook b(book);
    const bool fortran = order == "F";
    std::vector<GpuTiffRead> reads;
    std::vector<uint64_t> outBytes;   // (for a file that is changed before the library looks at it)
    typedef PyLender<GpuTiffScratch> Lender;
    std::shared_ptr<Lender> who;
    // (whatever is thrown once it is made, and where Python ends this thread as it asks for the GIL, too)
    struct Settled { Lender* of; ~Settled(){ if(of) of->settle(); } } settled{nullptr};
    uint64_t writes = 0;
    try{
    if(numThreads < 0) throw pybind11::value_error("num_threads must be at least 1");
    if(order != "C" && order != "F") throw pybind11::value_error("order must be 'C' or 'F', not '" + order + "'");
    TiffInfos infos;
    for(const auto &r : requests){
        const std::string &fileName = std::get<0>(r);
        const std::vector<uint64_t> &zRange = std::get<1>(r);
        TiffInfo tinfo;
        openInfo(fileName, tinfo, zRange.empty(), infos);
        const uint64_t z = sliceRange(fileName, tinfo, zRange).second;
        if(tinfo.bits != 8 && tinfo.bits != 16 && tinfo.bits != 32 && tinfo.bits != 64)
            raiseRuntimeError("\"" + fileName + "\" has " + std::to_string(tinfo.bits) + "-bit samples, which cannot be read");
        // (NumPy's type string of numpyDtype's type, made here: NumPy 2 makes a dtype's text with Python code, where a
        // KeyboardInterrupt that came while the file was opened would be raised, inside the binding: see GpuBook)
        const uint16_t one = 1;
        const bool little = *(const uint8_t*)&one == 1;
        const std::string want = std::string(1, tinfo.bits == 8 ? '|' : little ? '<' : '>') +
                                 (tinfo.sampleFormat == 3 && tinfo.bits >= 16 ? 'f' : tinfo.sampleFormat == 2 ? 'i' : 'u') +
                                 std::to_string(tinfo.bits/8);
        const std::string &have = std::get<3>(r);
        // (one-byte types: NumPy's "|u1" and "<u1" are the same)
        if(have != want && !(have.size() == 3 && want.size() == 3 && have.substr(1) == want.substr(1) && want[2] == '1'))
            throw pybind11::value_error("out has data type " + have + ", not the file's " + want + " (\"" + fileName + "\")");
        std::vector<uint64_t> cShape = {z, tinfo.y, tinfo.x}, fShape = {tinfo.y, tinfo.x};
        if(tinfo.samples > 1){ cShape.push_back(tinfo.samples); fShape.push_back(tinfo.samples); }
        fShape.push_back(z);
        uint64_t bytes = tinfo.bits/8;
        for(const uint64_t n : cShape) bytes *= n;
        writes += bytes;
        const std::vector<uint64_t> cOne(cShape.begin() + 1, cShape.end()), fOne(fShape.begin(), fShape.end() - 1);
        const std::vector<uint64_t> &shape = std::get<4>(r), &wantShape = fortran ? fShape : cShape, &wantOne = fortran ? fOne : cOne;
        if(shape != wantShape && !(z == 1 && shape == wantOne))
            throw pybind11::value_error("out must have the shape read_tiff returns, " + shapeText(wantShape) + " (\"" + fileName + "\")");
        outBytes.push_back(tinfo.bits/8);
        for(const uint64_t n : shape) outBytes.back() *= n;
        reads.push_back(GpuTiffRead{fileName, zRange, (void*)(uintptr_t)std::get<2>(r)});
    }
    if(!lender.is_none()){
        who = Lender::make(lender, box, book[1], book[2]);
        settled.of = who.get();
        who->writes(writes);
    }
    }
    // (refused before the library runs: nothing queued, nothing to keep)
    CPPTIFF_RETHROW_FORCED_UNWIND
    catch(...){ b.leave(); throw; }
    const CallThreads threads(numThreads);
    std::string err;
    uint8_t bad = 0;
    const char* lost = nullptr;
    GpuTiffScratch scratch;
    scratch.base = (void*)(uintptr_t)scratchPtr;
    scratch.bytes = scratchPtr ? scratchBytes : 0;
    scratch.keep = lend >= 0 && (lend & 1);
    scratch.nothingCached = lend >= 0 && (lend & 4);
    // (the wrapper does: see _lend_told)
    scratch.tellsGivenBack = 1;
    scratch.fromDevice = lend >= 0 && (lend & 8);
    scratch.askShort = lend >= 0 && (lend & 16);
    scratch.fillBlock = lend >= 0 && (lend & 32);
    scratch.letGo = lend >= 0 && (lend & 64) ? 1 : 0;
    scratch.lender = who ? who->lender() : nullptr;
    alsoTells(scratch.lender);
    double shortIn = 0;
    b.started();
    {
        GilReleased release;
        const auto t0 = std::chrono::steady_clock::now();
        try{
            // (gone before release asks for the GIL)
            struct Returned { Lender* of; ~Returned(){ if(of) Lender::Returned{*of}; } } const returned{who.get()};
            bad = gpuReadTiff(reads, fortran, (void*)(uintptr_t)stream, (int)numThreads, err, lend >= 0 || scratch.lender ? &scratch : nullptr, &outBytes);
            if(who) who->over();
        }
        CPPTIFF_RETHROW_FORCED_UNWIND
        catch(...){ lost = CPPTIFF_GPU_ERROR_PREFIX "could not confirm that the GPU finished this read; its work may still write into out"; }
        if(scratch.isShort) shortIn = 1e-9 + std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - scratch.pinning);
    }
    if(who){
        settled.of = nullptr;
        who->settle();
        // (no memory for it: the wrapper is told nothing)
        try{ b.asked(who->outcome()); }
        catch(const std::exception&){ PyErr_Clear(); }
    }
    b.end(bad, err, lost, "its work may still write into out", scratch.needed, scratch.isShort ? scratch.least : scratch.used, scratch.startShort, shortIn);
}

// Writes GPU memory: x by y pixels of samples samples, z slices, at ptr, of NumPy type string typestr, row-major
// (z, y, x[, c]), or with fortran MATLAB's column-major (y, x[, c], z), as pybind11_write_tiff writes them, with
// the GPU work on stream (a CUDA stream handle, 0 for the default stream). The GIL is released while the file is
// written. book: see GpuBook. lend, scratchPtr, scratchBytes: as for pybind11_read_tiff_gpu, but for lend's bits that
// only reads use (from 8 on), which are not passed on.
void pybind11_write_tiff_gpu(const std::string &fileName, const uint64_t ptr, const std::string &typestr, const uint64_t x,
                             const uint64_t y, const uint64_t z, const uint64_t samples, const std::string &compression,
                             const bool fortran, const uint64_t tile, const int64_t numThreads, const uint64_t stream,
                             const pybind11::tuple &book, const int lend = -1, const uint64_t scratchPtr = 0,
                             const uint64_t scratchBytes = 0){
    const GpuBook b(book);
    const char kind = typestr.size() >= 3 ? typestr[1] : '?';
    const uint64_t bytes = typestr.size() >= 3 ? std::strtoull(typestr.c_str() + 2, nullptr, 10) : 0;
    try{
    if(numThreads < 0) throw pybind11::value_error("num_threads must be at least 1");
    if((kind != 'u' && kind != 'i' && kind != 'f') || (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8) || (kind == 'f' && bytes == 1))
        throw pybind11::type_error("data type " + typestr + " cannot be written: use integers of 8, 16, 32 or 64 bits, "
                                   "or floats of 16, 32 or 64 bits");
    if(typestr[0] == '>') throw pybind11::value_error("data must be in this machine's byte order");
    }
    // (refused before the library runs: nothing queued, nothing to keep)
    CPPTIFF_RETHROW_FORCED_UNWIND
    catch(...){ b.leave(); throw; }
    const uint16_t sampleFormat = kind == 'i' ? 2 : kind == 'f' ? 3 : 1;
    const CallThreads threads(numThreads);
    std::string err;
    uint8_t bad = 0;
    const char* lost = nullptr;
    GpuTiffScratch scratch;
    scratch.base = (void*)(uintptr_t)scratchPtr;
    scratch.bytes = scratchPtr ? scratchBytes : 0;
    scratch.keep = lend >= 0 && (lend & 1);
    scratch.nothingCached = lend >= 0 && (lend & 4);
    // (the wrapper does: see _lend_told)
    scratch.tellsGivenBack = 1;
    b.started();
    {
        GilReleased release;
        try{
            bad = gpuWriteTiff(fileName.c_str(), (const void*)(uintptr_t)ptr, x, y, z, bytes*8, samples, sampleFormat, compression, "w",
                               fortran, tile, (void*)(uintptr_t)stream, (int)numThreads, err, lend >= 0 ? &scratch : nullptr);
        }
        CPPTIFF_RETHROW_FORCED_UNWIND
        catch(...){ lost = CPPTIFF_GPU_ERROR_PREFIX "could not confirm that the GPU finished this write; its work may still read the data"; }
    }
    b.end(bad, err, lost, "its work may still read the data", scratch.needed, scratch.used, scratch.startShort);
}

pybind11::tuple pybind11_gpu_available(){
    std::string why;
    bool ok;
    {
        GilReleased release;
        ok = gpuReadTiffAvailable(why);
    }
    return pybind11::make_tuple(ok, why);
}

pybind11::tuple pybind11_gpu_nvcomp_version(){
    std::string version, why;
    bool ok;
    {
        GilReleased release;
        ok = gpuTiffNvcompVersion(version, why);
    }
    if(ok) return pybind11::make_tuple(version, std::string());
    return pybind11::make_tuple(pybind11::none(), why);
}

PYBIND11_MODULE(cpptiff, m) {
	pybind11::module::import("numpy");
	// (pybind11 looks up NumPy's functions at their first use, with its own gil_scoped_release: here, not in a thread's first call)
	pybind11::dtype::of<uint16_t>();

    m.doc() = "cpp-tiff python bindings";

    cutShortError = PyErr_NewExceptionWithDoc("cpptiff.CutShortError",
        "The file is cut short or damaged: its list of directories breaks off. Raised by get_image_shape and by reads\n"
        "without a z_range. slices is the number of slices that can be read, with z_range=(0, slices).", PyExc_RuntimeError, nullptr);
    if(!cutShortError) throw pybind11::error_already_set();
    m.add_object("CutShortError", pybind11::reinterpret_borrow<pybind11::object>(cutShortError));

	m.def("pybind11_read_tiff", &pybind11_read_tiff, pybind11::arg("fileName"), pybind11::arg("zRange") = std::vector<uint64_t>{},
	      pybind11::arg("numThreads") = 0, pybind11::arg("out") = pybind11::none(), pybind11::arg("order") = "C", "Read a tiff file");

	m.def("pybind11_write_tiff", &pybind11_write_tiff, pybind11::arg("fileName"), pybind11::arg("data"), pybind11::arg("transpose"), pybind11::arg("compression"), pybind11::arg("tile") = 0,
	      pybind11::arg("numThreads") = 0, "Write a tiff file");

	m.def("pybind11_get_image_shape", &pybind11_get_image_shape, "Get the image shape without reading the entire image");

	// (module_local: a second copy of the package in the process, under another name, registers its own)
	pybind11::class_<TiffInfos>(m, "TiffInfos", pybind11::module_local(), "What a call has read of its files so far, each once").def(pybind11::init<>());
	m.def("pybind11_read_shape", &pybind11_read_shape, "The shape and data type read_tiff returns for a file's slices");

	m.def("pybind11_read_tiff_gpu", &pybind11_read_tiff_gpu, pybind11::arg("requests"), pybind11::arg("order"),
	      pybind11::arg("numThreads"), pybind11::arg("stream"), pybind11::arg("book"), pybind11::arg("lend") = -1,
	      pybind11::arg("scratchPtr") = 0, pybind11::arg("scratchBytes") = 0, pybind11::arg("lender") = pybind11::none(),
	      pybind11::arg("box") = pybind11::none(), "Read tiff files into GPU memory");
	LenderPython::get().find();
	m.def("pybind11_gpu_forked", [](){ LenderPython::get().forked(); }, "In a forked child: gc's threshold as the parent had it, if a question was on, and this thread's number (lender.h)");
	m.def("pybind11_gpu_would_serve", [](const uint64_t bytes){ wouldServe() = bytes; }, pybind11::arg("bytes"),
	      "By lend before it answers -1: how many bytes a piece has that would serve once the strips are read");
	m.def("pybind11_gpu_others", [](const pybind11::object &frames, const unsigned long caller, const pybind11::tuple &quiet, const pybind11::tuple &ours, const pybind11::object &idle){
	          const long n = AtRest::others(frames.ptr(), caller, quiet.ptr(), ours.ptr(), idle.ptr());
	          if(PyErr_Occurred()) throw pybind11::error_already_set();
	          return n;
	      }, "How many other threads have a frame (threads_at_rest.h)");
	m.def("pybind11_gpu_audited", &isAudited, "Whether the program has an audit hook (lender.h)");
	m.def("pybind11_gpu_asking", [](const double ms, const bool again){
	          const bool never = PyLender<GpuTiffScratch>::never();
	          PyLender<GpuTiffScratch>::waitsMs() = ms;
	          if(again) PyLender<GpuTiffScratch>::never() = false;
	          return never;
	      }, "For the tests: how long a read waits for lend and for back, and whether it may ask after one that took longer; whether one did");
	m.def("pybind11_threads_why_not", [](const int refuses){
	          if(refuses >= 0) PythonThreads::refuses() = refuses;
	          const char* const why = AtRest::whyNot();
	          return std::string(why ? why : "");
	      }, pybind11::arg("refuses") = -1, "Why the last look did not find the other threads at rest, where it is not that one was just at work "
	      "(threads_at_rest.h). refuses, for the tests: 1 from now on as where the system does not let a process read its own memory so, 0 not any more");
	m.def("pybind11_gpu_ends", [](const bool look){
	          // (the end of another interpreter is not the program's)
	          return look ? Door::isShut() : PyInterpreterState_Get() != PyInterpreterState_Main() || Door::shuts();
	      }, pybind11::arg("look") = false, "As Python ends, for atexit: from now on no read borrows. False: a thread of the library's was still on "
	      "its way to the GIL after 5 s (lender.h). look, for the tests: whether that was called");
	m.def("pybind11_gpu_clocks", [](const double ms){
	          Questions::ahead() = Questions::ahead() + ms;
	          return Questions::readings().load();
	      }, "For the tests: the clock by which reads look when a question was, moved on by ms; how often the other threads' clocks were read");

	m.def("pybind11_gpu_available", &pybind11_gpu_available, "Whether GPU reads can run here, and if not, why");
	m.def("pybind11_gpu_nvcomp_version", &pybind11_gpu_nvcomp_version, "The nvCOMP GPU reads and writes use, and if none, why");
	m.def("pybind11_write_tiff_gpu", &pybind11_write_tiff_gpu, pybind11::arg("fileName"), pybind11::arg("ptr"), pybind11::arg("typestr"),
	      pybind11::arg("x"), pybind11::arg("y"), pybind11::arg("z"), pybind11::arg("samples"), pybind11::arg("compression"),
	      pybind11::arg("fortran"), pybind11::arg("tile"), pybind11::arg("numThreads"), pybind11::arg("stream"), pybind11::arg("book"),
	      pybind11::arg("lend") = -1, pybind11::arg("scratchPtr") = 0, pybind11::arg("scratchBytes") = 0, "Write GPU memory as a TIFF file");

	// (the GIL released: another thread's read may be loading nvCOMP meanwhile, for seconds from slow storage, and the
	// library's lock is held for all of it)
	m.def("pybind11_gpu_set_nvcomp", &gpuReadTiffSetNvcompLibrary, pybind11::call_guard<GilReleased>(),
	      "Where to load nvCOMP from, before the first GPU read");
	m.def("pybind11_gpu_set_aside_on", [](int device){
		GilReleased release;
		return gpuTiffSetAsideOn(device);
	}, pybind11::arg("device"), "Whether timed-out GPU work may still run on that device: 1, 0, or -1 (cannot tell)");
	m.def("pybind11_gpu_nothing_set_aside", &gpuTiffNothingSetAside,
	      "1 when no timed-out GPU work is set aside or marked anywhere in the process (two atomic loads), else 0");
	m.def("pybind11_gpu_gave_back", &gpuTiffGaveBack, pybind11::arg("device"), pybind11::call_guard<GilReleased>(),
	      "An allocator gave GPU memory it cached on that device back to it: see gpuTiffGaveBack");
	// (the library's own word, from a read of no files, which touches no GPU and no driver: GpuTiffScratch's point 15)
	m.def("pybind11_gpu_borrows", [](){
	          // (one that counts as a lender: without both functions it would go as none, and be left unwritten; reason is then what
	          // the library says, and Off where it says nothing)
	          GpuTiffScratch::Lender lender;
	          lender.lend = [](void*, const GpuTiffScratch::Need*, GpuTiffScratch::Piece*) -> uint64_t { return 0; };
	          lender.back = [](void*, uint64_t, uint64_t){};
	          lender.reason = GpuTiffScratch::Off;
	          GpuTiffScratch scratch;
	          scratch.lender = &lender;
	          std::string err;
	          gpuReadTiff({}, false, nullptr, 1, err, &scratch);
	          return lender.reason != GpuTiffScratch::Off;
	      }, "Whether the library tells a read that asks (lend 16) that it is short of GPU memory");
	m.def("pybind11_gpu_release_buffers", [](){
	          GilReleased release;
	          gpuReleaseTiffBuffers();
	      }, "Free the GPU and pinned host memory GPU reads and writes keep for the next call");

	// (the first call may load the driver, which can take long, and whose start forks where the device files are missing:
	// the GIL released for it. Once a call has returned, none loads it any more, nor waits for the library's lock behind a
	// load, and the GIL is kept: every lent call makes this one, and getting the GIL back can take milliseconds. Restore
	// loads nothing and takes no lock. A Python thread started during a load can still stop all of Python until the load
	// ends, whoever holds the GIL here: glibc starts no thread while another one is inside dlopen)
	const auto relax = []() -> int {
		static std::atomic<bool> called{false};
		if(called.load()) return gpuTiffRelaxCaptureMode();
		GilReleased release;
		const int mode = gpuTiffRelaxCaptureMode();
		called = true;
		return mode;
	};
	m.def("pybind11_gpu_relax_capture_mode", relax,
	      "Set the calling thread's CUDA stream capture mode to relaxed; returns the mode it had, or -1 when nothing was changed");

	m.def("pybind11_gpu_restore_capture_mode", &gpuTiffRestoreCaptureMode, pybind11::arg("mode"),
	      "Set the calling thread's CUDA stream capture mode back to what pybind11_gpu_relax_capture_mode returned");

	// (both in one step of the interpreter: an interrupt as the mode is relaxed, or before it is set back, cannot leave it relaxed)
	m.def("pybind11_gpu_relaxed", [relax](const pybind11::function &f) -> pybind11::object {
		struct Back{ const int mode; ~Back(){ gpuTiffRestoreCaptureMode(mode); } } back{relax()};
		PyObject* got = nullptr;
		orSleepAsPythonEnds([&]{ got = PyObject_CallObject(f.ptr(), nullptr); });
		if(!got) throw pybind11::error_already_set();
		return pybind11::reinterpret_steal<pybind11::object>(got);
	}, pybind11::arg("f"), "Call f() with the calling thread's CUDA stream capture mode relaxed, and set it back: returns what it returned, or raises");

	m.def("pybind11_default_threads", &callThreads,
	      "The threads a call uses by default from the calling thread (OMP_NUM_THREADS, or every CPU)");
}
