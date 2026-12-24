// The thread on which a GPU read asks its caller to lend it memory, and gives that back (GpuZarrScratch::Lender in
// gpureadzarr.h says what is asked and answered). The same file in cpp-zarr and in its sibling library cpp-tiff: Scratch is the
// library's struct, Inside its insideQuestion(). Internal to the library (not installed); in an unnamed namespace, so that no name
// of it is among the library's exports.
#ifndef LENDER_FORM_H
#define LENDER_FORM_H
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#if defined(__GLIBCXX__)
#include <cxxabi.h>
#endif
#if defined(__linux__) && defined(__GLIBC__)
#include <pthread.h>
#include <sched.h>
#endif
// A forced unwind (pthread_exit, a cancelled thread) is no C++ exception and has no object: libstdc++ matches it with a handler for
// abi::__forced_unwind & by a type of its own, and __cxa_begin_catch gives the handler a null pointer ("No sensible value to return",
// eh_catch.cc). The handlers below name no object and only throw on, so the null reference is never used; but it is bound, which the
// undefined-behavior sanitizer reports: not checked in the one function that has them (both names: in a template GCC 12 makes the
// check of null for either)
#if defined(__has_attribute)
#if __has_attribute(no_sanitize)
#define LENDER_FORM_FORCED_UNWIND __attribute__((no_sanitize("null", "alignment")))
#endif
#endif
#ifndef LENDER_FORM_FORCED_UNWIND
#define LENDER_FORM_FORCED_UNWIND
#endif

namespace {
// What only the thread that called the library can say: made first of all at its entry, before a call is handed to another thread
// (a forked child's), and passed on. context: goes into Need::callerContext
struct CallerFacts {
    void* context = nullptr;
    template <class Current> static CallerFacts here(Current current){ CallerFacts f; f.context = current(); return f; }
};

// A thread that is made or woken while OpenMP's threads still spin on every CPU, as they do for some ms after a parallel region, waits in
// line behind one of them, for up to 11 ms, where its caller, who waits for it, leaves a CPU free. So the caller puts it on its own CPU
// before it wakes it (bring), and the first thing the thread then does is to take back the CPUs it had (leave), those of its caller, so
// that no other thread that it starts is left with one. Both with the lock held under which the thread sees what it was woken for: whatever
// it was doing as its CPUs changed, it takes that lock before anything else, and has them all again then. Only the asking thread's CPUs
// ever change, never the caller's. A thread's set of CPUs is its own, not the process's. A failure is no error: the thread then waits in
// line as any other. If it cannot have its CPUs back it asks for all there are, of which the system gives those the process may use, and
// this is never done again in the process
#if defined(__linux__) && defined(__GLIBC__)
std::atomic<bool> callerCpuNever{false};
class CallerCpu {
public:
    // (t: running, and not yet past its last look at the lock: the call for a thread that has ended would change the caller's own CPUs in
    // some versions of glibc)
    void bring(std::thread &t){
        const int cpu = callerCpuNever.load() ? -1 : sched_getcpu();
        if(cpu < 0 || cpu >= CPU_SETSIZE || sched_getaffinity(0, sizeof all, &all) || CPU_COUNT(&all) < 2 || !CPU_ISSET(cpu, &all)) return;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        moved = !pthread_setaffinity_np(t.native_handle(), sizeof one, &one) || moved;
    }
    void leave(){
        if(!moved) return;
        moved = false;
        if(!sched_setaffinity(0, sizeof all, &all)) return;
        callerCpuNever.store(true);
        for(int n = 0; n < CPU_SETSIZE; n++) CPU_SET(n, &all);
        sched_setaffinity(0, sizeof all, &all);
    }
private:
    cpu_set_t all;
    bool moved = false;
};
#else
struct CallerCpu { void bring(std::thread &){} void leave(){} };
#endif

// Started at the first question, ended with the call. Never kept for the next one: a thread that lives on can hold the last trace of the
// program's objects (free-threaded Python: outputs outlived their function). Inside() is a flag of each thread, set while lend or back
// runs: a call that they make into the library must not wait for the one that waits for them. The object belongs to one thread, the
// one that made it: constructor, lend, claim, back and destructor
template <class Scratch, bool &(*Inside)()> class LenderThread {
    typedef typename Scratch::Lender Lender;
    typedef typename Scratch::Need Need;
    typedef typename Scratch::Piece Piece;
public:
    // first: the library's, on the new thread before the first question (its CUDA context and capture mode); once, and again at the next
    // question if it threw: that one's answer is 0 and its reason Threw, though the lender was not asked
    LenderThread(Lender &who, std::function<void()> first) : l(who), before(std::move(first)) {}
    ~LenderThread(){
        // (pieces out that nobody asked back, as after an exception between lend and back: before claim nothing of the read has touched
        // them; after it what the read did in them is not known)
        if(out){
            l.state = l.claim.load() == Scratch::InUse ? Scratch::MayRun : Scratch::Unused;
            l.reason = Scratch::Threw;
            back(l.state, Scratch::Threw);
        }
        if(!t.joinable()) return;
        {
            std::lock_guard<std::mutex> g(m);
            if(!gone) cpu.bring(t);
            want = End;
        }
        cv.notify_all();
        t.join();
    }
    LenderThread(const LenderThread&) = delete;
    LenderThread& operator=(const LenderThread&) = delete;
    // 0: nothing; k: offer k-1, its pieces in p, which has eight places and is cleared first. As often as the library likes, one question
    // at a time: after one that only looked (Need::onlyLook: nothing is out then, whatever it answers), one answered with nothing (as
    // Unread) and one whose pieces are back. Not while pieces are out, nor once back has failed or the thread was ended: 0 and Threw then,
    // the lender not asked and claim left as it is, since the pieces before may still be in use
    uint64_t lend(const Need &n, Piece* p){
        if(out || lost){ l.reason = Scratch::Threw; return 0; }
        need = &n; pieces = p; got = 0;
        for(int i = 0; i < 8; i++) p[i] = Piece();
        l.reason = Scratch::NoReason;
        l.claim.store(Scratch::Untouched);
        if(!t.joinable()){
            try{ t = std::thread([this]{ run(); }); }
            catch(...){ l.reason = Scratch::NoThread; return 0; }
        }
        if(!ask(Lend)){ l.reason = Scratch::Threw; return 0; }
        out = got != 0 && !n.onlyLook;
        if(got > n.count){                                  // (names no offer: what it took, if anything, goes back unused)
            if(out) back(Scratch::Unused, Scratch::Threw);
            l.reason = Scratch::Threw;
            return 0;
        }
        return got;
    }
    // Before the read queues anything that touches the pieces, its first copy to them and a memset too; again for each part, if it likes.
    // false: the lender has taken them back by itself (see Lender::claim): back(Unused, TakenBack), and on by the plan for a read
    // that was lent nothing. false too where nothing is out: before a question, after one that only looked, and once the pieces are back
    bool claim(){
        uint64_t was = Scratch::Untouched;
        return out && (l.claim.compare_exchange_strong(was, Scratch::InUse) || was == Scratch::InUse);
    }
    // For pieces that are out, once: with nothing out the lender is not called, and the answer is true. false: the thread was ended from
    // outside, or back threw: the pieces are not known to be back then, and this call asks no more
    bool back(const uint64_t state, const uint64_t reason){
        if(!out) return true;
        out = false; st = state; why = reason;
        lost = !ask(Back);
        if(lost) l.reason = Scratch::Threw;
        return !lost;
    }
private:
    enum { Idle, Lend, Back, End };
    bool ask(const int what){
        std::unique_lock<std::mutex> g(m);
        if(gone) return false;
        cpu.bring(t);
        want = what; ok = false;
        // (the thread, on this CPU now, would find the lock taken)
        g.unlock();
        cv.notify_all();
        g.lock();
        cv.wait(g, [&]{ return want == Idle || gone; });
        lost = lost || gone;
        return ok;
    }
    LENDER_FORM_FORCED_UNWIND void run(){
        struct Gone { LenderThread &x; ~Gone(){ { std::lock_guard<std::mutex> g(x.m); x.gone = true; } x.cv.notify_all(); } } gone_{*this};
        bool begun = false;
        std::unique_lock<std::mutex> g(m);
        for(;;){
            cv.wait(g, [&]{ return want != Idle; });
            cpu.leave();
            const int w = want;
            if(w == End) return;
            g.unlock();
            bool fine = false;
            try{
                if(!begun){ if(before) before(); begun = true; }
                struct In { ~In(){ Inside() = false; } } in;
                Inside() = true;
                if(w == Lend) got = l.lend(l.arg, need, pieces); else l.back(l.arg, st, why);
                fine = true;
            }
#if defined(__GLIBCXX__)
            catch(abi::__forced_unwind &){ throw; }   // (Python up to 3.13 ends a thread that asks for the GIL as it shuts down; from 3.14 on it hangs)
#endif
            catch(...){ got = 0; }
            g.lock();
            ok = fine; want = Idle;
            cv.notify_all();
        }
    }
    Lender &l;
    const std::function<void()> before;
    std::thread t; std::mutex m; std::condition_variable cv; CallerCpu cpu;
    int want = Idle; bool ok = false, gone = false, out = false, lost = false;
    const Need* need = nullptr; Piece* pieces = nullptr;
    uint64_t got = 0, st = 0, why = 0;
};
}  // namespace
#endif
