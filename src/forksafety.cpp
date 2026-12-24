// fork() and the library: see forksafety.h
#include "forksafety.h"
#if !defined(_WIN32)
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <thread>
#include <omp.h>
#include <pthread.h>
#if defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace cpptiff_fork {

std::atomic<int> forked{0};

namespace {

// What a parallel region of the calling thread would run with, for the child's thread for regions to
// take on:
// - the number of threads (omp_get_max_threads: OMP_NUM_THREADS, omp_set_num_threads, the bindings'
//   num_threads), held to the thread limit (OMP_THREAD_LIMIT), and one inside an active region of the
//   caller's own unless regions may nest: a region is not nested on the child's thread, so there the
//   caller's nesting is answered here;
// - whether the runtime may use fewer (OMP_DYNAMIC or omp_set_dynamic).
// Not taken on, as they are the process's and the same for a thread the library starts: the thread
// limit itself, the binding policy and the places, the wait policy and the stack size. The CPUs the
// child's thread and its team may run on are those of the forking thread when the child's first call
// starts them, as a team of the caller's own would have them from its first region.
struct Caller {
    int threads, dynamic;
    // (of the calling thread)
    Caller() : threads(team()), dynamic(omp_get_dynamic()) {}
    static bool mayNest(){
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 9
        // (GCC's OpenMP before 5.0: nesting is a setting of its own, off unless asked for)
        if(!omp_get_nested()) return false;
#endif
        return omp_get_active_level() < omp_get_max_active_levels();
    }
    // The threads of a parallel region of the calling thread that has no num_threads clause
    static int team(){
        int n = omp_get_max_threads();
        const int limit = omp_get_thread_limit();
        if(limit > 0 && n > limit) n = limit;
        if(omp_in_parallel() && !mayNest()) n = 1;
        return n > 1 ? n : 1;
    }
    // (on the thread that takes it on)
    void take() const {
        omp_set_dynamic(dynamic);
        omp_set_num_threads(threads);
    }
};

// A thread of a child for the parallel regions of the thread that forked (started by its first call). Never destroyed: as
// the child ends through exit(), called by another of its threads, the forking thread may be in a call, or make one after
class RegionThread {
    std::mutex calls;   // (held for a whole call, and to end the thread)
    std::mutex m;
    std::condition_variable cv;
    const std::function<void()>* job = nullptr;
    const Caller* caller = nullptr;
    std::exception_ptr error;
    bool busy = false, stop = false;
    std::thread t;
    void work(){
        std::unique_lock<std::mutex> lk(m);
        while(true){
            cv.wait(lk, [&]{ return busy || stop; });
            if(!busy) return;
            lk.unlock();
            std::exception_ptr e;
            try{
                caller->take();
                (*job)();
            }
            catch(...){
                e = std::current_exception();
            }
            lk.lock();
            error = e;
            busy = false;
            cv.notify_all();
        }
    }
public:
    RegionThread() = default;
    RegionThread(const RegionThread&) = delete;
    RegionThread& operator=(const RegionThread&) = delete;
    // Ends the thread, for the library's unload (its code goes with it), unless it is in a call: then the process is
    // ending, and the thread with it. The next call, if there is one, starts another
    void end(){
        std::unique_lock<std::mutex> c(calls, std::try_to_lock);
        if(!c || !t.joinable()) return;
        {
            std::lock_guard<std::mutex> g(m);
            stop = true;
        }
        cv.notify_all();
        t.join();
        stop = false;
    }
    // false, with the reason in why: no thread to be had, f not run (the call fails, as a read or write does when it
    // cannot get what it needs)
    bool run(const std::function<void()> &f, const Caller &who, std::string* why){
        std::lock_guard<std::mutex> c(calls);
        if(!t.joinable()){
            try{
                t = std::thread(&RegionThread::work, this);
            }
            catch(const std::exception &e){
                if(why) *why = std::string("could not start a thread for the call in this child made by fork() (")+e.what()+")";
                return false;
            }
        }
        std::unique_lock<std::mutex> lk(m);
        job = &f;
        caller = &who;
        busy = true;
        cv.notify_all();
        cv.wait(lk, [&]{ return !busy; });
        job = nullptr;
        if(error){
            std::exception_ptr e = error;
            error = nullptr;
            std::rethrow_exception(e);
        }
        return true;
    }
};

// The process's state (made while the library loads; never destroyed, as a child of a fork may run its
// handlers until it ends)
struct State {
    std::mutex* guarded[8];
    std::atomic<int> nGuarded{0};
    pthread_t forker;
    RegionThread region;
    State(){ pthread_atfork(&State::prepare, &State::parent, &State::child); }
    static State& get(){
        static State* s = new State();
        return *s;
    }
    static void prepare(){
        State &s = get();
        for(int i = 0; i < s.nGuarded.load(std::memory_order_acquire); i++) s.guarded[i]->lock();
    }
    static void parent(){
        State &s = get();
        for(int i = s.nGuarded.load(std::memory_order_acquire)-1; i >= 0; i--) s.guarded[i]->unlock();
    }
    static void child(){
        State &s = get();
        for(int i = s.nGuarded.load(std::memory_order_acquire)-1; i >= 0; i--) s.guarded[i]->unlock();
        // (the parent's region thread, if any, is not in the child: made anew, the old one not destroyed)
        new (&s.region) RegionThread();
        s.forker = pthread_self();
        forked.fetch_add(1, std::memory_order_release);
    }
};

// Whether calls whose regions would run with one thread stay on the thread that forked
bool direct(){
    static const bool d = [](){
        const char* e = std::getenv("CPPTIFF_FORK_DIRECT");
        return !(e && !std::strcmp(e, "0"));
    }();
    return d;
}

// Registers the handlers as the library loads, and ends a child's region thread with the library (its
// code goes with it). glibc ties handlers registered by pthread_atfork to the library that registered them
// and drops them when it is unloaded (__cxa_finalize); macOS keeps them, so that a fork after an unload
// called into unmapped code and crashed: there the library stays loaded until the process ends, as on
// Windows (winruntime.cpp): the handle is never closed
struct Owner {
    Owner(){
        State::get();
#if defined(__APPLE__)
        Dl_info self;
        if(dladdr(reinterpret_cast<const void*>(&forkerNeedsRegionThread), &self) && self.dli_fname)
            dlopen(self.dli_fname, RTLD_NOW | RTLD_NODELETE);
#endif
    }
    ~Owner(){ State::get().region.end(); }
} owner;

}

bool forkerNeedsRegionThread(){
    if(!pthread_equal(pthread_self(), State::get().forker)) return false;
    return !(direct() && Caller::team() == 1);
}

bool forkerNeedsRegionThreadFor(int team){
    if(!pthread_equal(pthread_self(), State::get().forker)) return false;
    return !(direct() && team <= 1);
}

bool onRegionThread(const std::function<void()> &f, std::string* why){
    return State::get().region.run(f, Caller(), why);
}

void onRegionThread(const std::function<void()> &f){
    std::string why;
    if(!onRegionThread(f, &why)) printf("Error: %s\n", why.c_str());
}

void guardAcrossFork(std::mutex &m){
    State &s = State::get();
    const int i = s.nGuarded.load(std::memory_order_relaxed);
    if(i < 8){
        s.guarded[i] = &m;
        s.nGuarded.store(i+1, std::memory_order_release);
    }
}

}
#endif
