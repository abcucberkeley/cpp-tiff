#ifndef CPPTIFF_PYTHON_LENDER_H
#define CPPTIFF_PYTHON_LENDER_H
// The two Python functions with which a GPU read borrows idle memory in the middle of its call (GpuTiffScratch::Lender in gpureadtiff.h says
// when it is asked), for the binding of the read. The binding's lender is (lend, back[, kind[, when]]), kind and when as in Lender, and its box a list:
//   lend(box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller)   offers: ((bytes, pieces, ms), ...); caller: the
//     thread that called the library. -> 0 or None: nothing; (-1, bytes): nothing now, but a piece fits once the part has been read, that of the offer of so many bytes (-1 alone: it is not said which); or (k, ((address, bytes), ...)):
//     offers[k-1], with its pieces. What it takes is in box from before it asks an allocator for it, so that an error at any point leaves it to be found there
//   back(box, state, reason)   gives back, or after MayRun keeps, everything in box, and takes each block out of it once that is done
// The library calls both on a thread of its own, on which Python runs no signal handler, while the calling thread waits in the library without
// the GIL. Here and not in Python, where one failing line would skip the next:
// - no garbage collection starts from the first step of a question until its blocks are back: a finalizer is the program's code, and can wait for a lock
//   that the calling thread holds, which waits for this one. gc's threshold is 0 meanwhile, and gc.isenabled() stays as it is: CuPy's
//   pool switches collection off and back at each request
// - no exception leaves either of them. What lend had taken goes back first; only then is the exception's text asked for, which can be the program's
//   code. The read goes on as without lend
// - back is called once more where it raised or left a block in box; what is left then is kept for the life of the process
#include <pybind11/pybind11.h>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
inline bool pythonIsEnding(){
#if PY_VERSION_HEX >= 0x030D0000
    return Py_IsFinalizing();
#else
    return _Py_IsFinalizing();
#endif
}

// What the two threads need of Python's own modules, looked up as this module is imported: nothing is imported on the library's thread
struct LenderPython {
    PyObject *gcDisable = nullptr, *gcEnable = nullptr, *gcIsOn = nullptr, *gcGet = nullptr, *gcSet = nullptr, *zero = nullptr, *mainThread = nullptr;
    static LenderPython &get(){ static LenderPython p; return p; }
    void find(){
        const pybind11::module_ gc = pybind11::module_::import("gc");
        gcDisable = pybind11::object(gc.attr("disable")).release().ptr();
        gcEnable = pybind11::object(gc.attr("enable")).release().ptr();
        gcIsOn = pybind11::object(gc.attr("isenabled")).release().ptr();
        gcGet = pybind11::object(gc.attr("get_threshold")).release().ptr();
        gcSet = pybind11::object(gc.attr("set_threshold")).release().ptr();
        zero = pybind11::make_tuple(0).release().ptr();
        mainThread = pybind11::object(pybind11::module_::import("threading").attr("main_thread")).release().ptr();
    }
    // From here on no collection starts by itself; with the GIL, as all below
    void hold(){
        if(holds++) return;
        const Off off(*this);
#if PY_VERSION_HEX >= 0x030C0000
        // (one that is due already would run at the next line of Python, whatever the threshold: this drops it, as collection is off)
        if(PyErr_CheckSignals()) PyErr_Clear();
#endif
        // (0 already: the program's own, which stays)
        PyObject* now = threshold();
        if(now && PyObject_IsTrue(now) == 1){
            std::swap(noted, now);
            Py_XDECREF(PyObject_CallObject(gcSet, zero));
        }
        Py_XDECREF(now);
        PyErr_Clear();
    }
    // The last one out: the threshold as it was, unless the program has set one since
    void letGo(){ if(holds > 0 && !--holds) giveBack(); }
    // In a forked child, which has none of the threads that were in
    void forked(){
        if(holds) giveBack();
        holds = 0;
    }
private:
    int holds = 0;
    PyObject* noted = nullptr;
    // Collection switched off for the lines that change the threshold: get_threshold and set_threshold make tuples, which could start a
    // collection, or have one marked as due
    struct Off {
        const LenderPython &p;
        const bool on;
        explicit Off(const LenderPython &q) : p(q), on(quiet(q.gcIsOn)) { if(on) quiet(p.gcDisable); }
        ~Off(){ if(on) quiet(p.gcEnable); }
        Off(const Off&) = delete;
        Off& operator=(const Off&) = delete;
    };
    void giveBack(){
        if(!noted) return;
        const Off off(*this);
        PyObject *now = threshold(), *back = now && PyObject_IsTrue(now) == 0 ? PyTuple_Pack(1, noted) : nullptr;
        if(back) Py_XDECREF(PyObject_CallObject(gcSet, back));
        Py_XDECREF(back);
        Py_XDECREF(now);
        Py_CLEAR(noted);
        PyErr_Clear();
    }
    PyObject* threshold() const {
        PyObject *all = PyObject_CallObject(gcGet, nullptr), *one = all && PyTuple_Check(all) && PyTuple_GET_SIZE(all) ? PyTuple_GET_ITEM(all, 0) : nullptr;
        Py_XINCREF(one);
        Py_XDECREF(all);
        return one;
    }
    // f(), a built-in of gc; whether it returned something true
    static bool quiet(PyObject* f){
        PyObject* r = PyObject_CallObject(f, nullptr);
        const bool yes = r && PyObject_IsTrue(r) == 1;
        Py_XDECREF(r);
        PyErr_Clear();
        return yes;
    }
};

// Which thread may ask: the one place that says so. The main one: while it waits in the library no signal handler can run and Python
// cannot begin to end. Beside a read on another thread it can, and up to 3.13 the library's thread is ended as it then asks for the GIL
inline bool mayAsk(){
    if(pythonIsEnding()) return false;
    const pybind11::object main = pybind11::reinterpret_steal<pybind11::object>(PyObject_CallObject(LenderPython::get().mainThread, nullptr));
    if(!main) throw pybind11::error_already_set();
    const pybind11::object ident = main.attr("ident");
    return !ident.is_none() && ident.cast<unsigned long>() == PyThread_get_thread_ident();
}

template <class Scratch> class PyLender {
public:
    // With the GIL, before the library is entered. who: the binding's lender, None: nobody lends; box: an empty list; outs, kept: the call's keep and kept. All four by value: a
    // caller may give temporaries
    PyLender(pybind11::object whoIn, pybind11::object boxIn, pybind11::object outsIn, pybind11::object keptIn)
        : who(std::move(whoIn)), box(std::move(boxIn)), outs(std::move(outsIn)), kept(std::move(keptIn)) {
        if(who.is_none()) return;
        if(!PyTuple_Check(who.ptr()) || PyTuple_GET_SIZE(who.ptr()) < 2 || PyTuple_GET_SIZE(who.ptr()) > 4 || !PyList_CheckExact(box.ptr()) || PyList_GET_SIZE(box.ptr()))
            throw pybind11::value_error("lender must be (lend, back[, kind[, when]]), and box an empty list");
        if(PyTuple_GET_SIZE(who.ptr()) > 2) l.kind = pybind11::handle(PyTuple_GET_ITEM(who.ptr(), 2)).cast<uint64_t>();
        if(PyTuple_GET_SIZE(who.ptr()) > 3) l.when = pybind11::handle(PyTuple_GET_ITEM(who.ptr(), 3)).cast<uint64_t>();
        // (the library takes a kind above 3 for no lender, and leaves such a one unwritten)
        if(l.kind > 3) throw pybind11::value_error("a lender's kind is 0 to 3");
        if(!mayAsk()) return;
        caller = PyThread_get_thread_ident();
        l.arg = this;
        l.lend = [](void* self, const typename Scratch::Need* need, typename Scratch::Piece* pieces){ return static_cast<PyLender*>(self)->lend(*need, pieces); };
        l.back = [](void* self, uint64_t state, uint64_t reason){ static_cast<PyLender*>(self)->back(state, reason); };
        given = true;
    }
    PyLender(const PyLender&) = delete;
    PyLender& operator=(const PyLender&) = delete;
    ~PyLender(){ settle(); }

    // For Scratch::lender; null: nobody lends
    typename Scratch::Lender* lender(){ return given ? &l : nullptr; }

    // Once the library has returned or thrown, with the GIL: a block still out, as after its thread was ended, is kept for good, and collection is as it was
    void settle(){
        if(!given) return;
        given = false;
        if(PyList_GET_SIZE(box.ptr())){
            stuck = true;
            if(wrong.empty()) say("back", "the library's thread ended with a block out");
            keepBox();
        }
        collect();
    }

    // What became of the question, after settle: (state, reason, ownBatches, batches, askMs, backMs, what went wrong in lend or back or None, whether a
    // block could not be given back and is kept, whether back raised, or lend an error that says that an allocator is not as the wrapper knows it)
    pybind11::tuple outcome() const {
        return pybind11::make_tuple(l.state, wrong.empty() ? l.reason : (uint64_t)Scratch::Threw, l.ownBatches, l.batches, l.askMs, l.backMs,
                                    wrong.empty() ? pybind11::object(pybind11::none()) :
                                    pybind11::reinterpret_steal<pybind11::object>(PyUnicode_DecodeUTF8(wrong.data(), (Py_ssize_t)wrong.size(), "replace")), stuck, notKnown);
    }

private:
    struct Gil {
        const PyGILState_STATE s = PyGILState_Ensure();
        Gil() = default;
        ~Gil(){ PyGILState_Release(s); }
        Gil(const Gil&) = delete;
        Gil& operator=(const Gil&) = delete;
    };
    // The exception that is set, if any, taken away, with everything its traceback holds
    struct Raised {
        PyObject *type = nullptr, *value = nullptr, *trace = nullptr;
        Raised() = default;
        void fetch(){ PyErr_Fetch(&type, &value, &trace); }
        ~Raised(){ Py_XDECREF(trace); Py_XDECREF(value); Py_XDECREF(type); }
        Raised(const Raised&) = delete;
        Raised& operator=(const Raised&) = delete;
        // (by the class itself: one of the program's can have such a name)
        bool isNotKnown() const {
            for(PyObject* c : {PyExc_TypeError, PyExc_AttributeError, PyExc_NameError, PyExc_LookupError}) if(PyErr_GivenExceptionMatches(type, c)) return true;
            return false;
        }
    };
    void noCollection(){ if(!holds) LenderPython::get().hold(); holds = true; }
    void collect(){ if(holds) LenderPython::get().letGo(); holds = false; }

    void say(const char* where, const std::string &text){ wrong += (wrong.empty() ? "" : "; ") + std::string(where) + ": " + text; }
    void note(const char* where, const Raised &e){
        std::string text = PyType_Check(e.type) ? reinterpret_cast<PyTypeObject*>(e.type)->tp_name : "an exception";
        if(PyObject* s = e.value ? PyObject_Str(e.value) : nullptr){
            const char* u = PyUnicode_AsUTF8(s);
            if(u && *u) text += std::string(": ") + std::string(u).substr(0, 300);
            Py_DECREF(s);
        }
        PyErr_Clear();
        say(where, text);
    }
    // Everything in box into kept, which is kept for the life of the process
    void keepBox(){
        while(const Py_ssize_t n = PyList_GET_SIZE(box.ptr())){
            PyObject* o = PyList_GET_ITEM(box.ptr(), n - 1);
            // (no memory for the entry: a reference that nobody ever drops does the same)
            if(PyList_Append(kept.ptr(), o)) Py_INCREF(o);
            PyErr_Clear();
            if(PyList_SetSlice(box.ptr(), n - 1, n, nullptr)){ PyErr_Clear(); Py_INCREF(o); return; }
        }
    }
    // Everything in box given back, or after MayRun kept, by back; what is left after its second call is kept. The texts of its errors only then
    void giveBack(const uint64_t state, const uint64_t reason){
        Raised e[2];
        for(int i = 0; i < 2 && (!i || PyList_GET_SIZE(box.ptr())); i++){
            PyObject* r = PyObject_CallFunction(PyTuple_GET_ITEM(who.ptr(), 1), "OKK", box.ptr(), (unsigned long long)state, (unsigned long long)reason);
            e[i].fetch();
            Py_XDECREF(r);
        }
        if(PyList_GET_SIZE(box.ptr())){
            stuck = stuck || state != Scratch::MayRun;
            keepBox();
        }
        for(const Raised &x : e){
            if(!x.type) continue;
            // (whatever it is: the block may be lost, and so would be one of each further read)
            notKnown = true;
            note("back", x);
        }
        if(stuck && wrong.empty()) say("back", "it left a block");
    }

    uint64_t ask(const typename Scratch::Need &need, typename Scratch::Piece* pieces){
        PyObject* offers = PyTuple_New((Py_ssize_t)need.count);
        for(uint64_t i = 0; offers && i < need.count; i++){
            PyObject* o = Py_BuildValue("KKd", (unsigned long long)need.offers[i].bytes, (unsigned long long)need.offers[i].pieces, need.offers[i].ms);
            if(!o){ Py_CLEAR(offers); break; }
            PyTuple_SET_ITEM(offers, (Py_ssize_t)i, o);
        }
        const auto handle = [](void* p){ return (unsigned long long)reinterpret_cast<uintptr_t>(p); };
        PyObject* r = !offers ? nullptr :
            PyObject_CallFunction(PyTuple_GET_ITEM(who.ptr(), 0), "OOKKKOKKik", box.ptr(), outs.ptr(), handle(need.stream), handle(need.context), handle(need.callerContext),
                                  offers, (unsigned long long)need.part, (unsigned long long)need.restReads, (int)(need.onlyLook != 0), caller);
        Py_XDECREF(offers);
        const uint64_t k = r && r != Py_None ? answer(need, pieces, r) : 0;
        Py_XDECREF(r);
        return PyErr_Occurred() ? 0 : k;
    }
    // lend's answer read; an exception is set where it is none
    uint64_t answer(const typename Scratch::Need &need, typename Scratch::Piece* pieces, PyObject* r){
        if(PyLong_Check(r)){
            const long n = PyLong_AsLong(r);
            if(n == -1 && !PyErr_Occurred()) l.reason = Scratch::Unread;
            if(n == 0 || n == -1) return 0;
        }
        if(PyTuple_Check(r) && PyTuple_GET_SIZE(r) == 2 && PyLong_Check(PyTuple_GET_ITEM(r, 0)) && PyLong_AsLong(PyTuple_GET_ITEM(r, 0)) == -1 && !PyErr_Occurred()){
            const unsigned long long bytes = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(r, 1));
            if(PyErr_Occurred()) return 0;
            l.reason = Scratch::Unread;
            pieces[0].bytes = bytes;
            return 0;
        }
        PyErr_Clear();
        unsigned long long k = 0;
        PyObject* got = nullptr;
        if(!PyTuple_Check(r) || !PyArg_ParseTuple(r, "KO!", &k, &PyTuple_Type, &got)){
            if(!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "an answer that is neither 0 nor (k, pieces)");
            return 0;
        }
        const Py_ssize_t n = PyTuple_GET_SIZE(got);
        if(!k || k > need.count || n > 8 || (uint64_t)n != need.offers[k - 1].pieces){
            PyErr_SetString(PyExc_ValueError, "an answer that names no offer, or with other pieces than the offer it names");
            return 0;
        }
        for(Py_ssize_t i = 0; i < n; i++){
            unsigned long long base = 0, bytes = 0;
            PyObject* p = PyTuple_GET_ITEM(got, i);
            if(!PyTuple_Check(p)) PyErr_SetString(PyExc_TypeError, "a piece that is not (address, bytes)");
            if(PyErr_Occurred() || !PyArg_ParseTuple(p, "KK", &base, &bytes)) return 0;
            pieces[i] = {reinterpret_cast<void*>(static_cast<uintptr_t>(base)), bytes};
        }
        return k;
    }

    uint64_t lend(const typename Scratch::Need &need, typename Scratch::Piece* pieces){
        const Gil gil;
        noCollection();
        Raised e;
        const uint64_t k = ask(need, pieces);
        e.fetch();
        const bool out = k && !need.onlyLook;
        if(!out && PyList_GET_SIZE(box.ptr())) giveBack(Scratch::Unused, Scratch::Threw);
        if(e.type){
            l.reason = Scratch::Threw;
            notKnown = notKnown || e.isNotKnown();
            note("lend", e);
        }
        if(!out) collect();
        return k;
    }
    void back(const uint64_t state, const uint64_t reason){
        const Gil gil;
        noCollection();
        giveBack(state, reason);
        collect();
    }

    const pybind11::object who, box, outs, kept;
    typename Scratch::Lender l;
    unsigned long caller = 0;
    bool given = false, holds = false, stuck = false, notKnown = false;
    std::string wrong;
};
}  // namespace
#endif
