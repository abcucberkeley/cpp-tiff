// fork() and the library (internal to the library, not installed). A child made by fork() has only the
// thread that forked, and the rest of the library's state as it was then:
// - GCC's OpenMP (libgomp) keeps the thread's team of threads, which are not in the child: its next
//   parallel region of more than one thread waits for them forever (the workers of a training loader or
//   of a multiprocessing pool, made by fork() after the main process had read or written with more than
//   one thread, hung at their first read or write with more than one). So in such a child, the calls
//   that run parallel regions run them on a thread of the child when made on the thread that forked
//   (onRegionThread): OpenMP makes a team anew for it. Threads the child makes have teams of their own.
//   Always for calls whose regions would run with more than one thread (those of one thread stay on the
//   forking thread: see needRegionThread), also where the forking thread never ran a region of more than
//   one thread: nothing tells whether it has such a team (and the library would know of its own regions
//   only, not of those of other code that shares the OpenMP runtime, as wheels that bundle the same one
//   do).
//   The child's thread takes on, for each call, what the calling thread's own regions would run with:
//   OpenMP keeps the number of threads for each thread (omp_set_num_threads, which is how num_threads
//   reaches a read's regions: they have no clause of their own, or one that asks omp_get_max_threads),
//   and a thread the library starts begins with the process's default, OMP_NUM_THREADS or every CPU.
// - A lock that another thread held at the fork would be held in the child for good: the locks of the
//   library's process-wide tables are taken around fork() (guardAcrossFork), so that the child gets the
//   tables whole and unlocked.
// The names are the library's own and hidden: a class of one name defined inline in two libraries is
// one object to the loader where its symbols are exported (ELF's unique symbols, Mach-O's weak ones),
// whatever each library's copy looks like. cpp-zarr has the same design (its ForkSafety).
#ifndef CPPTIFF_FORKSAFETY_H
#define CPPTIFF_FORKSAFETY_H
#include <atomic>
#include <functional>
#include <mutex>
#include <string>

#if defined(_WIN32)
// (no fork())
namespace cpptiff_fork {
inline bool needRegionThread(){ return false; }
inline bool needRegionThreadFor(int){ return false; }
inline void onRegionThread(const std::function<void()> &f){ f(); }
inline bool onRegionThread(const std::function<void()> &f, std::string*){ f(); return true; }
inline void guardAcrossFork(std::mutex &){}
}
#else
#pragma GCC visibility push(hidden)
namespace cpptiff_fork {
// The forks this process is at the end of since the library was loaded (0: none)
extern std::atomic<int> forked;
bool forkerNeedsRegionThread();
bool forkerNeedsRegionThreadFor(int team);
// Whether this thread's parallel regions must run on another: in a child made by fork(), on the thread
// that forked, unless they would run with one thread. Calls of one thread stay on the forking thread
// (unless CPPTIFF_FORK_DIRECT=0): a region of one thread needs none of the threads GCC's OpenMP kept
// for that thread, and on the child's thread such a call would pay the hand-over, two thread switches.
// In a process that did not fork, one load.
inline bool needRegionThread(){
    return forked.load(std::memory_order_acquire) != 0 && forkerNeedsRegionThread();
}
// needRegionThread for a call whose regions run with team threads, whatever this thread's own regions would
// run with (num_threads clauses of the call's own, as the GPU reads' and writes' host work has)
inline bool needRegionThreadFor(int team){
    return forked.load(std::memory_order_acquire) != 0 && forkerNeedsRegionThreadFor(team);
}
// Run f on the child's thread for the parallel regions of the thread that forked (made on first use),
// with the threads this thread's regions would run with, and wait for it; an exception f throws is
// thrown here. When that thread cannot be started (out of threads or memory), f is not run: the second
// form returns false with the reason in why, the first prints it (the callers' results then stay the
// failure they start as).
void onRegionThread(const std::function<void()> &f);
bool onRegionThread(const std::function<void()> &f, std::string* why);
// Hold m around fork() (m must never be held while taking another lock given here; called while the
// library loads, by the constructors of its static objects)
void guardAcrossFork(std::mutex &m);
}
#pragma GCC visibility pop
#endif

#endif
