// A stand-in for the CUDA driver, for checks without a GPU of what GPU reads do as GPU memory runs short: device memory is
// host memory with a budget (each buffer of 1 MiB or more in pages of 2 MiB, the small ones sharing pages), and every
// kernel cpp-tiff's reads launch runs at once on the calling thread. Not a model of speed.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <mutex>
#include <string>
#include <atomic>
#include <condition_variable>
#include <thread>
#include <pthread.h>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>
#define X extern "C" __attribute__((visibility("default")))
typedef int R; typedef unsigned long long P;
static std::mutex M;
struct A { size_t n; unsigned long long id; int handle = -1; };     // (handle: of mapped memory, see cuMemMap; -1: cuMemAlloc's)
static std::map<P, A> mem;
// (pinned buffers: their bytes, and whether page tables on the device hold them. tableStep: a page of 2 MiB is taken for so many bytes pinned
// in all, where the device has it, and never comes back, as measured on GPUs; 0: none is)
struct Pinned { size_t n; bool mapped; void* base; size_t bytes; };
static std::map<void*, Pinned> pinned;
// (behind pinned memory are 256 MiB that nothing may touch, so that a write past its end, also one far past it, stops the test. They take no memory)
static void* hostTake(const size_t n, void*& base, size_t& bytes){
    const size_t page = 4096, whole = (n + page - 1)/page*page;
    bytes = whole + ((size_t)256 << 20);
    base = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if(base == MAP_FAILED) return nullptr;
    if(mprotect(base, whole, PROT_READ | PROT_WRITE)){ munmap(base, bytes); return nullptr; }
    return (char*)base + (whole - n)/64*64;
}
static uint64_t tableStep = 0, tables = 0, mapped = 0, mappedMost = 0, pinnedFreed = 0;
static unsigned long long nextId = 1;
static uint64_t total = 8ull << 30, outside = 0, small = 0, big = 0, peak = 0;
// (so many buffers of 1 MiB or more made, and none after them; -1: no such limit)
static long allowed = -1;
static std::atomic<long> launches{0}, copies{0}, refused{0}, allocs{0}, queries{0}, frees{0}, resets{0}, calls{0};
static std::mutex namesM;
static std::map<std::string, long> byName;
static std::atomic<bool> names{false};
static void called(const char* const what){ calls.fetch_add(1); if(names){ std::lock_guard<std::mutex> g(namesM); byName[what]++; } }
static std::atomic<bool> hangs{false}, works{true};
static uint64_t used(){ const uint64_t pg = 2u << 20; return big + (small + pg - 1)/pg*pg + tables*pg; }
static int ctxObj; static thread_local void* cur = nullptr;
X void fake_free(uint64_t f){ std::lock_guard<std::mutex> g(M); const uint64_t u = used(); outside = total > u + f ? total - u - f : 0; peak = u; allowed = -1; }
// (from now on n buffers of 1 MiB or more, and then none, whatever is reported free; until the next fake_free)
X void fake_allow(long n){ std::lock_guard<std::mutex> g(M); allowed = n; }
// (requests for 1 MiB or more refused: of those from now on, count from the first-th on; count 0: none)
static long memAsked = 0, memFirst = 0, memCount = 0;
X void fake_refuse(long first, long count){ std::lock_guard<std::mutex> g(M); memAsked = 0; memFirst = first; memCount = count; }
// (the last n bytes of what is reported free never given to a request for 1 MiB or more, as drivers do with some)
static uint64_t kept = 0;
X void fake_last(uint64_t n){ std::lock_guard<std::mutex> g(M); kept = n; }
// (the i-th of the device's buffers there are: its number, which no other gets, and its bytes; 0 after the last)
X unsigned long long fake_memid(int i, uint64_t* n){ std::lock_guard<std::mutex> g(M); for(auto &m : mem) if(!i--){ *n = m.second.n; return m.second.id; } return 0; }
X uint64_t fake_used(){ std::lock_guard<std::mutex> g(M); return used(); }
X uint64_t fake_peak(){ std::lock_guard<std::mutex> g(M); return peak; }
// (parts placed, and, since they were last read, buffers refused and made, and questions for the free memory)
X long fake_launches(){ return launches; }
X long fake_refused(){ return refused.exchange(0); }
X long fake_allocs(){ return allocs.exchange(0); }
// (the calls of the driver, of every kind, since the last look)
X long fake_calls(){ return calls.exchange(0); }
// (and every call by the function's name, since fake_names(1): how many of each)
X void fake_names(int on){ std::lock_guard<std::mutex> g(namesM); byName.clear(); names = on != 0; }
X long fake_named(int i, char* name, size_t n){ std::lock_guard<std::mutex> g(namesM); for(auto &x : byName) if(!i--){ std::snprintf(name, n, "%s", x.first.c_str()); return x.second; } return 0; }
X long fake_queries(){ return queries.exchange(0); }
// (buffers of 1 MiB or more freed since last read)
X long fake_frees(){ return frees.exchange(0); }
// (the context reset: every allocation gone, pinned memory too; how often that was)
static void allEnd();
static uint64_t mappedBytes();
X void fake_reset(){ allEnd(); std::lock_guard<std::mutex> g(M); for(auto &m : mem) if(m.second.handle < 0) std::free((void*)m.first); for(auto &p : pinned) munmap(p.second.base, p.second.bytes);
    // (mapped memory is the device's, not the context's, and outlives it)
    for(auto m = mem.begin(); m != mem.end(); ) if(m->second.handle < 0) m = mem.erase(m); else ++m;
    pinned.clear(); big = mappedBytes(); small = tables = mapped = mappedMost = 0; resets++; }
X long fake_resets(){ return resets; }
// (whether work queued from now on, on any stream but the default one, goes on without end, until it is told not to. A stream or an
// event with no such work before it is done at once, as on a GPU: hung counts the times, and a stream or event notes the one its work is of)
static std::atomic<long> hung{0};
// (born: how many resets of the context there had been: the driver knows no stream and no event of before the last one)
// (late: copies to the device made on a stream, not the default one, wait there until the stream does something else, or is waited for or asked,
// itself or by an event recorded on it after them, and take what the host memory holds then. An event asked for them says "not ready" once, as a
// GPU's does while they run: a caller that does not ask again goes on without them. of, upTo: an event's stream, and its copies before it)
struct Copy { P to; const void* from; size_t n; };
struct Stream; static std::vector<Stream*> streams;
struct Stream { std::atomic<long> work{0}; long born = resets; std::vector<Copy> copies; size_t done = 0; Stream* of = nullptr; size_t upTo = 0; bool asked = false; std::chrono::steady_clock::time_point last{}; };
static std::atomic<bool> late{false};
// (when a stream was first asked since the last copies ran, 0: not yet)
static std::atomic<long long> firstAsked{0};
static std::mutex Q;
static std::vector<Stream*> waiting;
static void run(Stream* s, const size_t upTo){ if(s->done < upTo && s->done < s->copies.size()){ s->last = std::chrono::steady_clock::now(); firstAsked = 0; } for(; s->done < upTo && s->done < s->copies.size(); s->done++) std::memcpy((void*)s->copies[s->done].to, s->copies[s->done].from, s->copies[s->done].n); }
static void ends(void* s){ if(s){ std::lock_guard<std::mutex> g(Q); run((Stream*)s, ~(size_t)0); } }
static void endsBefore(void* e){ std::lock_guard<std::mutex> g(Q); if(((Stream*)e)->of) run(((Stream*)e)->of, ((Stream*)e)->upTo); }
static void allEnd(){ std::lock_guard<std::mutex> g(Q); for(Stream* s : waiting) run(s, ~(size_t)0); }
// (how long a stream still says "not ready" after its copies, though an event behind them says they are done: microseconds from the
// first asking on, however late that comes, -1 for good)
static std::atomic<long> notReady{0};
X void fake_notready(long us){ notReady = us; }
static bool saysNot(const Stream* s){
    const long us = notReady;
    if(!us || !s || s->last == std::chrono::steady_clock::time_point{}) return false;
    const long long now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    long long first = 0;
    if(firstAsked.compare_exchange_strong(first, now)) first = now;
    return us < 0 || now - first < us*1000ll;
}
X void fake_late(int on){ allEnd(); late = on != 0; }
// (the streams with copies that wait there now)
X long fake_waiting(){ std::lock_guard<std::mutex> g(Q); long n = 0; for(const Stream* s : waiting) n += s->done < s->copies.size(); return n; }
static bool gone(void* s){ return s && ((Stream*)s)->born != resets; }
// (and a free waits while any such work is queued, on whatever stream, but here for 2 s at most: waits counts them. So do a module's load and
// nvCOMP's first batch in a context, in fakenvcomp6.cpp: as measured on two GPUs, where nothing else that the library calls did)
static std::atomic<bool> stuck{false};
static std::atomic<long> waits{0};
// (only: the one stream whose work hangs, where a test names it, and those told to wait for it)
static std::atomic<void*> only{nullptr};
// (queued: the pieces of work queued on other streams than that one, and early: those of them that could run while its work does, since they were last read)
static std::atomic<long> queuedAll{0}, queuedEarly{0};
static bool busy(const long work);
// (the pieces of work queued, and the calls that make or free memory or wait for a stream, since last read)
static std::atomic<long> driverCalls{0};
X long fake_drivercalls(){ return driverCalls.exchange(0); }
// (onlynext: that stream is the one that work is queued on next)
static std::atomic<bool> onlyNext{false};
X void fake_onlynext(){ onlyNext = true; }
static void queue(void* s, const bool waits_ = false){
    driverCalls++;
    if(s && onlyNext.exchange(false)) only = s;
    if(only && s != only && !waits_){ queuedAll++; queuedEarly += hangs && !(s && busy(((Stream*)s)->work)); }
    if(s && hangs && (waits_ || !only || s == only)){ ((Stream*)s)->work = hung.load(); stuck = true; }
}
// (with fake_hang(1): every stream there is has work that does not end, as something beside the library's own would leave there; a free does not wait for it here)
X void fake_allbusy(){ std::lock_guard<std::mutex> g(Q); for(Stream* s : streams) if(s->born == resets) s->work = hung.load(); }
X long fake_queued(){ return queuedAll.exchange(0); }
X long fake_early(){ return queuedEarly.exchange(0); }
X void fake_only(void* s){ only = s; }
static void behind(){
    if(!hangs || !stuck) return;
    waits++;
    for(int i = 0; i < 2000 && hangs; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}
X long fake_waits(){ return waits.exchange(0); }
X void fake_behind(){ behind(); }
static bool busy(const long work){ return hangs && work == hung.load(); }
X void fake_hang(int on){ if(on){ hung++; stuck = false; } hangs = on != 0; }
// (a call kept under way beside others, for as long as a test needs: a thread that called fake_hold(1) stays in its first question for an
// event after a kernel it launched, where a read waits for its part and holds no lock, until any thread calls fake_hold(0). fake_held: there.
// fake_letgo(n): those go on that called fake_hold(1) before the last n of the threads that did)
static std::atomic<bool> holds{false}, held{false};
static std::atomic<int> holders{0}, goneOn{0};
static thread_local int holdHere = 0, holder = 0;    // (1: at the next question after a launch; 2: launched)
X void fake_hold(int on){ holds = on != 0; if(on){ holdHere = 1; holder = ++holders; } }
X void fake_letgo(int but){ goneOn = holders - but; }
X int fake_held(){ return held; }
static void hold(){
    if(holdHere != 2) return;
    holdHere = 0;
    held = true;
    while(holds && holder > goneOn) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    held = false;
}
// (0: the kernels do nothing, and strips count as decoded: for tests of the memory alone)
X void fake_work(int on){ works = on != 0; }
X int fake_works(){ return works; }
// (from the launch after so many more on, every call that uses the context returns code, as after an error that ends it; code 0: as before)
static std::atomic<long> endsAfter{-1};
static std::atomic<int> endsWith{0}, ended{0};
X void fake_ended(long after, int code){ ended = 0; endsWith = code; endsAfter = code ? after : -1; if(code && !after) ended = code; }
// Kernels of the program's own that take a while (fake_kernel: ms of them on stream s, behind what is there; the bytes at p are v once it ends). A
// stream's work ends at until, stream 0's too, and what waits for an event recorded behind them ends no sooner. This driver's own work runs on the
// calling thread, which first waits for them. A blocking stream (made with flag 0) and stream 0 wait for each other's; cuStreamQuery says nothing of that
typedef std::chrono::steady_clock Clock;
struct Kernel { Clock::time_point until; P p; size_t n; unsigned char v; };
static std::mutex K;
static std::vector<Kernel> kernels;
static std::map<void*, Clock::time_point> untils;    // (by stream; stream 0: null)
static std::set<void*> blocking;
static std::atomic<bool> timed{false};               // (none so far: nothing of this is looked at)
static Clock::time_point untilOf(void* s, const bool alone = false){
    if(!timed) return Clock::time_point();
    std::lock_guard<std::mutex> g(K);
    Clock::time_point t = untils[s];
    if(!alone && s && blocking.count(s)) t = std::max(t, untils[nullptr]);
    if(!alone && !s) for(void* b : blocking) t = std::max(t, untils[b]);
    return t;
}
static void settle(const Clock::time_point t){
    if(!timed) return;
    std::this_thread::sleep_until(t);
    std::lock_guard<std::mutex> g(K);
    for(size_t i = 0; i < kernels.size();) if(kernels[i].until <= t){ if(kernels[i].n) std::memset((void*)kernels[i].p, kernels[i].v, kernels[i].n); kernels.erase(kernels.begin() + (long)i); } else i++;
}
// (fake_oneline: a stream's query says that it is not ready as long as any stream has such work, as where they share a queue of the driver's)
static std::atomic<bool> oneLine{false};
X void fake_oneline(int on){ oneLine = on != 0; }
static Clock::time_point untilAny(){
    std::lock_guard<std::mutex> g(K);
    Clock::time_point t;
    for(const auto &x : untils) t = std::max(t, x.second);
    return t;
}
X void fake_kernel(void* s, double ms, P p, size_t n, int v){
    timed = true;
    const Clock::time_point t = std::max(Clock::now(), untilOf(s)) + std::chrono::microseconds((long)(1000*ms));
    std::lock_guard<std::mutex> g(K);
    kernels.push_back({t, p, n, (unsigned char)v});
    untils[s] = t;
}
// (the calls that make, free, copy, launch or wait, by name and size, since fake_log(1): how many of each)
static std::atomic<bool> logs{false};
static std::mutex L;
static std::map<std::string, long> logged;
static void note(const char* what, const uint64_t n = 0){ if(logs){ std::lock_guard<std::mutex> g(L); logged[std::string(what) + (n ? " " + std::to_string(n) : "")]++; } }
X void fake_log(int on){ std::lock_guard<std::mutex> g(L); logged.clear(); logs = on != 0; }
X long fake_logged(int i, char* name, size_t n){ std::lock_guard<std::mutex> g(L); for(auto &x : logged) if(!i--){ std::snprintf(name, n, "%s", x.first.c_str()); return x.second; } return 0; }
// (events recorded on a stream and questions for it since fake_seen; events made and not destroyed; calls for an event with no context current)
static std::mutex W;
static void* seenStream = nullptr;
static long seenRecords = 0, seenQueries = 0;
static std::atomic<long> eventsLeft{0}, noContext{0};
X void fake_seen(void* s){ std::lock_guard<std::mutex> g(W); seenStream = s; seenRecords = seenQueries = 0; }
X long fake_records(){ std::lock_guard<std::mutex> g(W); return seenRecords; }
X long fake_streamqueries(){ std::lock_guard<std::mutex> g(W); return seenQueries; }
X long fake_eventsleft(){ return eventsLeft; }
X long fake_nocontext(){ return noContext.exchange(0); }
// (things refused as they are made, kind 0: events that can be timed, 1: other events, 2: streams: count of them from the first-th from now on)
static std::atomic<long> makesAsked[3], makesFirst[3], makesCount[3];
X void fake_makes(int kind, long first, long count){ makesAsked[kind] = 0; makesFirst[kind] = first; makesCount[kind] = count; }
static bool refusedMake(const int kind){ const long k = makesAsked[kind]++; return k >= makesFirst[kind] && k - makesFirst[kind] < makesCount[kind]; }
// Captures of a stream (cuStreamBeginCapture_v2; mode 0: global, 1: thread local, 2: relaxed). One is spoiled by an event recorded on its stream or,
// for a blocking stream, on stream 0, and by the calls that CUDA calls unsafe: those of its own thread unless mode is 2, and with mode 0 those of
// any thread, unless that thread's own mode is relaxed
struct Capture { void* s; int mode; std::thread::id by; bool whole; };
static std::mutex Cm;
static std::vector<Capture> captures;
static std::atomic<int> capturing{0};
static thread_local int captureMode = 0;
X R cuThreadExchangeStreamCaptureMode(int* mode){ called(__func__); std::swap(*mode, captureMode); return 0; }
X R cuStreamBeginCapture_v2(void* s, int mode){ called(__func__); std::lock_guard<std::mutex> g(Cm); captures.push_back({s, mode, std::this_thread::get_id(), true}); capturing++; return 0; }
X R cuStreamEndCapture(void* s, void** graph){ called(__func__);
    std::lock_guard<std::mutex> g(Cm);
    for(size_t i = 0; i < captures.size(); i++) if(captures[i].s == s){ const bool whole = captures[i].whole; captures.erase(captures.begin() + (long)i); capturing--; *graph = whole ? &captures : nullptr; return whole ? 0 : 901; }
    return 400;
}
X R cuGraphDestroy(void*){ called(__func__); return 0; }
X R cuStreamIsCapturing(void* s, int* status){ called(__func__); std::lock_guard<std::mutex> g(Cm); *status = 0; for(auto &x : captures) if(x.s == s) *status = x.whole ? 1 : 2; return 0; }
static R unsafe(){
    if(!capturing || captureMode == 2) return 0;
    std::lock_guard<std::mutex> g(Cm);
    R r = 0;
    for(auto &x : captures) if(x.mode == 0 || (x.mode == 1 && x.by == std::this_thread::get_id())){ x.whole = false; r = 900; }
    return r;
}
static bool spoils(void* s){
    if(!capturing) return false;
    std::lock_guard<std::mutex> g(Cm);
    bool r = false;
    for(auto &x : captures) if(x.s == s || (!s && blocking.count(x.s))){ x.whole = false; r = true; }
    return r;
}
// A block of the device's memory that a read's parts run in (fake_block: from now on; n 0: none). A part's front is what is copied, set to 0 and read as
// tables there, its rest what its strips decode into, with the marks and nvCOMP's work memory. Wrong, and counted: a front not before all strips of a part under
// way, its own too, places of two parts under way or of one that overlap, a place out of the block, a rest or work memory that does not begin at a page of
// 4 KiB. A part is over once an event behind its check was seen done
struct Place { P at; size_t n; };
struct Runs { std::vector<Place> front, rest; Place temp{0, 0}; bool checked = false, over = false; };
static std::mutex Bm;
static Place watched{0, 0};
static std::map<void*, Runs> runs;
static std::atomic<long> misplaced{0}, inBlock{0};
static std::string firstWrong;
X void fake_block(P at, size_t n){ std::lock_guard<std::mutex> g(Bm); watched = {at, n}; runs.clear(); misplaced = 0; inBlock = 0; firstWrong.clear(); }
X long fake_misplaced(){ return misplaced; }
X long fake_inblock(){ return inBlock; }    // (the parts' decoded places seen there)
X const char* fake_wrong(){ return firstWrong.c_str(); }
static void wrong(const char* what){ if(!misplaced++) firstWrong = what; }
static bool crosses(const Place &a, const Place &b){ return a.at < b.at + b.n && b.at < a.at + a.n; }
static void placed(void* q, const Place p, const int kind){    // (0: front, 1: rest, 2: work memory)
    std::lock_guard<std::mutex> g(Bm);
    if(!watched.n || !p.n || p.at + p.n <= watched.at || p.at >= watched.at + watched.n) return;
    if(p.at < watched.at || p.at + p.n > watched.at + watched.n) wrong("out of the block");
    {
        // (work of the program's that writes there and ends only after what this stream waits for)
        const Clock::time_point from = std::max(Clock::now(), untilOf(q));
        std::lock_guard<std::mutex> k(K);
        for(auto &x : kernels) if(x.n && crosses(p, {x.p, x.n}) && x.until > from) wrong("beside the program's work");
    }
    Runs &mine = runs[q];
    if(mine.over || (kind == 0 && mine.checked)) mine = Runs();
    // (a front begun anew, lower than all of it before: of a part given up before its strips, whose copies ended, tried again in another place)
    if(kind == 0 && mine.rest.empty() && !mine.temp.n && std::all_of(mine.front.begin(), mine.front.end(), [&](const Place &f){ return p.at < f.at; })) mine = Runs();
    if(kind && p.at % 4096) wrong("not at a page");
    for(auto &x : runs){
        const Runs &r = x.second;
        if(r.over) continue;
        const bool own = x.first == q;
        for(const Place &f : r.front){ if(kind ? f.at + f.n > p.at : !own && crosses(f, p)) wrong(kind ? "strips before a front" : "two fronts in one place"); }
        for(const Place &o : r.rest) if(kind ? (own ? kind == 2 && crosses(o, p) : crosses(o, p)) : p.at + p.n > o.at) wrong(kind ? "two parts' strips in one place" : "a front not before the strips");
        if(r.temp.n && (!own || kind != 2) && crosses(r.temp, p)) wrong("nvCOMP's memory in another's place");
    }
    if(kind == 2) mine.temp = {std::min(mine.temp.n ? mine.temp.at : p.at, p.at), std::max(mine.temp.n, p.n)};
    else (kind ? mine.rest : mine.front).push_back(p);
    inBlock += kind == 1;
}
X void fake_work_at(P at, size_t n, void* q){ placed(q, {at, n}, 2); }
static void partChecked(void* q){ std::lock_guard<std::mutex> g(Bm); if(watched.n && runs.count(q)) runs[q].checked = true; }
static void partSeen(void* q){ std::lock_guard<std::mutex> g(Bm); if(watched.n && runs.count(q) && runs[q].checked) runs[q].over = true; }
// (whether queued work of a part in the block has not ended: by the streams of its copies, its strips and nvCOMP's memory, and whether what is on them goes on, see fake_hang)
X int fake_blockinuse(){ std::lock_guard<std::mutex> g(Bm); for(auto &x : runs) if(x.first && (!x.second.front.empty() || !x.second.rest.empty() || x.second.temp.n) && busy(((Stream*)x.first)->work)) return 1; return 0; }
// (fake_stop: of the copies into the block from now on the first n are queued, the last of them, and all work after it, without end where hung is 1. how 0: the next call on its
// stream, or the first copy with n 0, says an error and queues nothing; 1: that copy's own call says one, though it is queued; 2: no call does. fake_stopped: the copies seen, and
// whether it came to that)
static std::atomic<long> stopAfter{-1}, stopSeen{0};
static std::atomic<int> howStop{0}, hungStop{0};
static std::atomic<bool> stopDone{false};
static std::atomic<void*> stopNext{nullptr};
X void fake_stop(long n, int how, int hung_){ howStop = how; hungStop = hung_; stopSeen = 0; stopDone = false; stopNext = nullptr; stopAfter = n; }
X int fake_stopped(long* seen){ *seen = stopSeen; return stopDone; }
static bool stopsHere(void* q){ if(!q || stopNext != q) return false; stopNext = nullptr; return true; }
// (before a copy is queued: 1 it is not and its call says an error, 2 it is and its call says one all the same)
static int stopCopy(void* q, const Place p){
    if(stopsHere(q)) return 1;
    if(stopAfter < 0) return 0;
    { std::lock_guard<std::mutex> g(Bm); if(!watched.n || !crosses(p, watched)) return 0; }
    if(!stopAfter){ stopAfter = -1; stopDone = true; return 1; }
    if(++stopSeen < stopAfter) return 0;
    stopAfter = -1;
    stopDone = true;
    if(hungStop) fake_hang(1);
    if(howStop == 0) stopNext = q;
    return howStop == 1 ? 2 : 0;
}
// (the thread that makes the n-th copy to the device from now on ended there, by an unwinding from outside; 0: none)
static std::atomic<long> exitAt{0};
// (launches refused for want of memory for the kernels: of those of from now on, count from the first-th on; count 0: none)
static std::atomic<long> launchAsked{0}, launchFirst{0}, launchCount{0};
X void fake_launchrefuse(long first, long count){ launchAsked = 0; launchFirst = first; launchCount = count; }
X void fake_exit(long n){ exitAt = n; }
X R cuInit(unsigned){ called(__func__); return 0; }
X R cuDriverGetVersion(int* v){ called(__func__); *v = 12080; return 0; }
X R cuGetErrorString(R r, const char** s){ called(__func__); *s = r == 2 ? "out of memory" : "a stand-in's error"; return 0; }
#ifdef FAKE_ROOM
static int endedNow();
#endif
// (the bytes from at on belong to another context, or to no memory at all (none); n 0: neither any more)
static P notOursAt = 0; static size_t notOursBytes = 0; static bool notOursNone = false; static int ctxOther;
X void fake_notours(P at, size_t n, int none){ std::lock_guard<std::mutex> g(M); notOursAt = at; notOursBytes = n; notOursNone = none; }
X R cuPointerGetAttribute(void* d, int a, P p){ called(__func__);
#ifdef FAKE_ROOM
    // (as after an error that ended the context: every question is answered with it)
    if(const int e = endedNow()) return e;
#endif
    std::lock_guard<std::mutex> g(M);
    auto it = mem.upper_bound(p);
    if(it == mem.begin()) return 1;
    --it;
    if(p >= it->first + it->second.n) return 1;
    const bool notOurs = p >= notOursAt && p < notOursAt + notOursBytes;
    if(notOurs && notOursNone) return 1;
    if(a == 1) *(void**)d = notOurs ? (void*)&ctxOther : (void*)&ctxObj; else if(a == 2) *(unsigned*)d = 2; else if(a == 7) *(unsigned long long*)d = it->second.id;
    else if(a == 9) *(int*)d = 0; else if(a == 8) *(unsigned*)d = 0; else return 1;
    return 0;
}
X R cuCtxGetCurrent(void** c){ called(__func__); *c = cur; return 0; }
X R cuCtxSetCurrent(void* c){ called(__func__); cur = c; return 0; }
X R cuDeviceGet(int* d, int){ called(__func__); *d = 0; return 0; }
X R cuDeviceGetCount(int* n){ called(__func__); *n = 1; return 0; }
X R cuDevicePrimaryCtxRetain(void** c, int){ called(__func__); *c = &ctxObj; return 0; }
// (these two only by the Python wrapper)
X R cuDevicePrimaryCtxGetState(int, unsigned* flags, int* active){ called(__func__); *flags = 0; *active = 1; return 0; }
X R cuDevicePrimaryCtxRelease(int){ called(__func__); return 0; }
static thread_local void* st[64]; static thread_local int sp = 0;
X R cuCtxPushCurrent_v2(void* c){ called(__func__); st[sp++] = cur; cur = c; return 0; }
X R cuCtxPopCurrent_v2(void** c){ called(__func__); if(c) *c = cur; cur = st[--sp]; return 0; }
X R cuCtxGetDevice(int* d){ called(__func__); *d = 0; return 0; }
// (FAKE_CC: the device's compute capability, major * 10 + minor; 0: none known)
static int capability(){ const char* const e = std::getenv("FAKE_CC"); return e ? std::atoi(e) : 80; }
// (FAKE_SMS: its multiprocessors. 108 with the 1.41 GHz it names: an A100, a card whose prices were measured, see src/gpu/pricedclock.h)
static int multiprocessors(){ const char* const e = std::getenv("FAKE_SMS"); return e ? std::atoi(e) : 80; }
X R cuDeviceGetAttribute(int* v, int a, int){ called(__func__); *v = a == 13 ? 1410000 : a == 75 ? capability()/10 : a == 76 ? capability()%10 : a == 16 ? multiprocessors() : a == 136 ? 0 : 1; return 0; }
struct F { std::string n; long born = resets; };
// (modules loaded since last read)
static std::atomic<long> modules{0};
X long fake_modules(){ return modules.exchange(0); }
// (what each module after a context's first one, that of the library's kernels, takes of the device's memory for good, as the one that the library loads
// before nvCOMP's start does on some GPUs)
static size_t moduleTakes = 0;
static long loadedIn = -1;
X void fake_moduletakes(size_t bytes){ moduleTakes = bytes; }
X R cuModuleLoadDataEx(void** m, const void*, unsigned, int*, void**){ called(__func__); if(ended) return ended; note("cuModuleLoad"); if(const R u = unsafe()) return u; behind();
    { std::lock_guard<std::mutex> g(M); if(moduleTakes && loadedIn == resets){ if(used() + outside + moduleTakes > total) return 2; outside += moduleTakes; } loadedIn = resets; }
    modules++; *m = new int; return 0; }
// (whether modules load as they are first used, as drivers do from 12.2 on. Else at once, for contexts whose kernels load after it was said)
static std::atomic<bool> lazyLoading{false};
X void fake_lazy(int on){ lazyLoading = on != 0; }
X R cuModuleGetLoadingMode(int* mode){ *mode = lazyLoading ? 2 : 1; return 0; }
X R cuModuleUnload(void*){ called(__func__); note("cuModuleUnload"); return 0; }
X R cuModuleGetFunction(void** f, void*, const char* n){ called(__func__); *f = new F{n}; return 0; }
// (each buffer of 1 MiB or more takes so many ms to make, and each to free)
static std::atomic<int> makeMs{0}, freeMs{0};
X void fake_slow(int make, int free){ makeMs = make; freeMs = free; }
// (fake_places(1): buffers of 1 MiB to 1 GiB at the lowest place that is free, each place 1 GiB of addresses; under M)
static bool places = false;
static std::map<void*, bool> placeOf;
X void fake_places(int on){ std::lock_guard<std::mutex> g(M); places = on != 0; }
static void* place(const size_t n){
    if(!places || n < (1u << 20) || n > (1u << 30)) return nullptr;
    for(auto &x : placeOf) if(!x.second){ x.second = true; return x.first; }
    void* q = mmap(nullptr, (size_t)1 << 30, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if(q == MAP_FAILED) return nullptr;
    placeOf[q] = true;
    return q;
}
X R cuMemAlloc_v2(P* p, size_t n){ called(__func__);
    if(n >= (1u << 20) && makeMs > 0) std::this_thread::sleep_for(std::chrono::milliseconds(makeMs));
    if(ended) return ended;
    note("cuMemAlloc", n);
    if(const R u = unsafe()) return u;
    std::lock_guard<std::mutex> g(M);
    if(!n) return 1;
    driverCalls++;
    const uint64_t pg = 2u << 20, s0 = small, b0 = big;
    if(n >= pg/2){ const long k = memAsked++; if(k >= memFirst && k - memFirst < memCount){ refused++; return 2; } }
    if(n >= pg/2 && allowed >= 0 && !allowed--){ allowed = 0; refused++; return 2; }
    if(n >= pg/2) big += (n + pg - 1)/pg*pg; else small += n;
    if(outside + used() + (n >= pg/2 ? kept : 0) > total){ small = s0; big = b0; refused++; return 2; }
    allocs++;
    peak = used() > peak ? used() : peak;
    void* q = place(n);
    if(!q && posix_memalign(&q, n >= pg ? pg : 4096, n)) return 2;
    if(works) std::memset(q, 0xA5, n);
    mem[(P)q] = {n, nextId++};
    *p = (P)q;
    return 0;
}
// (the blocks of exactly n bytes that are allocated)
X long fake_ofsize(size_t n){ std::lock_guard<std::mutex> g(M); long k = 0; for(auto &x : mem) k += x.second.n == n; return k; }
// (frees of memory that is not allocated, or no longer, as after a reset, and decode buffers passed to a placing kernel that the program does not hold, since last read)
static std::atomic<long> strays{0};
X long fake_strays(){ return strays.exchange(0); }
// (and of memory that a copy queued before still writes to: this driver ends the copy first, but a program may not count on it)
static std::atomic<long> inUse{0};
X long fake_freedinuse(){ return inUse.exchange(0); }
static bool written(const P p, const size_t n){
    std::lock_guard<std::mutex> g(Q);
    for(const Stream* s : waiting) for(size_t i = s->done; i < s->copies.size(); i++) if(s->copies[i].to < p + n && s->copies[i].to + s->copies[i].n > p) return true;
    return false;
}
X R cuMemFree_v2(P p){ called(__func__);
    if(freeMs > 0){ bool large; { std::lock_guard<std::mutex> g(M); auto it = mem.find(p); large = it != mem.end() && it->second.n >= (1u << 20); } if(large) std::this_thread::sleep_for(std::chrono::milliseconds(freeMs)); }
    if(ended) return ended;
    note("cuMemFree");
    if(const R u = unsafe()) return u;
    if(timed){ Clock::time_point t; { std::lock_guard<std::mutex> g(K); for(auto &x : untils) t = std::max(t, x.second); } settle(t); }
    behind();
    { std::lock_guard<std::mutex> g(M); auto it = mem.find(p); if(it != mem.end() && written(p, it->second.n)) inUse++; }
    driverCalls++;
    allEnd();
    std::lock_guard<std::mutex> g(M);
    auto it = mem.find(p);
    if(it == mem.end() || it->second.handle >= 0){ strays++; return 1; }
    const uint64_t pg = 2u << 20; const size_t n = it->second.n;
    if(n >= pg/2) frees++;
    if(n >= pg/2) big -= (n + pg - 1)/pg*pg; else small -= n;
    if(works) std::memset((void*)p, 0x5A, n);
    mem.erase(it);
    const auto at = placeOf.find((void*)p);
    if(at != placeOf.end()) at->second = false;
    else std::free((void*)p);
    return 0;
}
#ifndef FAKE_ROOM
// (a piece of physical memory, mapped nowhere: taken from what is free, and given back; or refused. pieces: how many were asked for)
static std::atomic<int> pieceNo{0};
static std::atomic<long> pieces{0};
X void fake_piece(int refused){ pieceNo = refused; }
X long fake_pieces(){ return pieces.exchange(0); }
X R cuMemGetAllocationGranularity(size_t* unit, const void*, int){ called(__func__); if(ended) return ended; *unit = 2u << 20; return 0; }
X R cuMemCreate(unsigned long long* h, size_t n, const void*, unsigned long long){ called(__func__); if(ended) return ended; note("cuMemCreate", n); pieces++; std::lock_guard<std::mutex> g(M); if(pieceNo || outside + used() + n > total) return 2; outside += n; *h = n; return 0; }
X R cuMemRelease(unsigned long long h){ called(__func__); std::lock_guard<std::mutex> g(M); outside -= h < outside ? h : outside; return 0; }
#endif
X R cuMemGetInfo_v2(size_t* f, size_t* t){ called(__func__); if(ended) return ended; note("cuMemGetInfo"); queries++; std::lock_guard<std::mutex> g(M); *t = total; const uint64_t u = outside + used(); *f = total > u ? total - u : 0; return 0; }
X R cuMemGetAddressRange_v2(P* b, size_t* n, P p){ called(__func__); std::lock_guard<std::mutex> g(M); auto it = mem.upper_bound(p); if(it == mem.begin()) return 1; --it; if(p >= it->first + it->second.n) return 1; if(b) *b = it->first; if(n) *n = it->second.n; return 0; }
// (pinned buffers of more than n bytes refused from now on; ~0: none)
static std::atomic<uint64_t> pinnedMost{~0ull};
X void fake_pinned(uint64_t n){ pinnedMost = n; }
// (requests for pinned memory refused: of those from now on, count from the first-th on; count 0: none)
static std::atomic<long> pinnedAsked{0}, refuseFirst{0}, refuseCount{0};
X void fake_pinnedrefuse(long first, long count){ pinnedAsked = 0; refuseFirst = first; refuseCount = count; }
X void fake_tables(uint64_t step){ std::lock_guard<std::mutex> g(M); tableStep = step; }
// (all the pinned memory there is, and the device's memory in such pages)
X uint64_t fake_pinnedheld(){ std::lock_guard<std::mutex> g(M); uint64_t t = 0; for(auto &p : pinned) t += p.second.n; return t; }
// (the bytes of pinned memory freed so far; the size of the i-th pinned buffer there is, 0 after the last)
X uint64_t fake_pinnedfreed(){ std::lock_guard<std::mutex> g(M); return pinnedFreed; }
X uint64_t fake_pinnedsize(int i){ std::lock_guard<std::mutex> g(M); for(auto &p : pinned) if(!i--) return p.second.n; return 0; }
X uint64_t fake_intables(){ std::lock_guard<std::mutex> g(M); return tables*(2u << 20); }
// (the most pinned memory that such pages held at once: they are never given back)
X uint64_t fake_mappedmost(){ std::lock_guard<std::mutex> g(M); return mappedMost; }
X R cuMemHostAlloc(void** p, size_t n, unsigned){ called(__func__);
    if(ended) return ended;
    note("cuMemHostAlloc", n);
    if(const R u = unsafe()) return u;
    const long k = pinnedAsked++;
    driverCalls++;
    if(n > pinnedMost || (k >= refuseFirst && k - refuseFirst < refuseCount)) return 2;
    std::lock_guard<std::mutex> g(M);
    void* base;
    size_t bytes;
    *p = hostTake(n, base, bytes);
    if(!*p) return 2;
    uint64_t more = 0;
    while(tableStep && (tables + more)*tableStep < mapped + n) more++;
    const bool fits = outside + used() + more*(2u << 20) <= total;
    if(fits){ tables += more; mapped += n; mappedMost = std::max(mappedMost, mapped); }
    pinned[*p] = {n, fits, base, bytes};
    return 0;
}
static std::atomic<long> hostFrees{0};
// (pinned buffers freed since last read)
X long fake_hostfrees(){ return hostFrees.exchange(0); }
X R cuMemFreeHost(void* p){ called(__func__);
    if(ended) return ended;
    note("cuMemFreeHost");
    if(const R u = unsafe()) return u;
    behind();
    driverCalls++;
    allEnd();
    std::lock_guard<std::mutex> g(M);
    hostFrees++;
    auto it = pinned.find(p);
    if(it == pinned.end()){ strays++; return 1; }
    if(it->second.mapped) mapped -= it->second.n;
    pinnedFreed += it->second.n;
    munmap(it->second.base, it->second.bytes);
    pinned.erase(it);
    return 0;
}
// (from p on, and before it, how many bytes may be touched: to the end of its allocation, through mapped memory piece after piece)
X size_t fake_onward(P p){
    std::lock_guard<std::mutex> g(M);
    auto it = mem.upper_bound(p);
    if(it == mem.begin() || (--it, p >= it->first + it->second.n)) return 0;
    P end = it->first + it->second.n;
    while(it->second.handle >= 0 && ++it != mem.end() && it->first == end && it->second.handle >= 0) end += it->second.n;
    return (size_t)(end - p);
}
X size_t fake_before(P p){
    std::lock_guard<std::mutex> g(M);
    auto it = mem.upper_bound(p);
    if(it == mem.begin() || (--it, p >= it->first + it->second.n)) return 0;
    P from = it->first;
    while(it->second.handle >= 0 && it != mem.begin() && (--it, it->second.handle >= 0 && it->first + it->second.n == from)) from = it->first;
    return (size_t)(p - from);
}
// (from p on, how many bytes are the part's on stream q alone: as fake_onward, but within the block of fake_block, and not into the work memory of its own or into
// anything of another part under way there)
X size_t fake_ownbehind(P p, P temp, void* q){
    size_t n = fake_onward(p);
    if(temp >= p) n = std::min<size_t>(n, (size_t)(temp - p));
    std::lock_guard<std::mutex> g(Bm);
    if(!watched.n || p < watched.at || p > watched.at + watched.n) return n;
    n = std::min<size_t>(n, (size_t)(watched.at + watched.n - p));
    for(auto &x : runs) if(x.first != q && !x.second.over){
        const Runs &r = x.second;
        for(const std::vector<Place>* const v : {&r.front, &r.rest}) for(const Place &o : *v) if(o.at >= p) n = std::min<size_t>(n, (size_t)(o.at - p));
        if(r.temp.n && r.temp.at >= p) n = std::min<size_t>(n, (size_t)(r.temp.at - p));
    }
    return n;
}
// (whether d to d + n lies in one allocation: the driver refuses a copy or a fill that goes on into the next, though they touch)
static bool within(const P d, const size_t n){ std::lock_guard<std::mutex> g(M); auto it = mem.upper_bound(d); if(it == mem.begin()) return false; --it;
    // (but on through memory mapped piece after piece)
    P end = it->first + it->second.n;
    while(d + n > end && it->second.handle >= 0 && ++it != mem.end() && it->first == end && it->second.handle >= 0) end += it->second.n;
    return d < end && d + n <= end; }
// (the allocation at p made two that touch, the first of n bytes, and with n 0 one again, as it has to be when it is freed)
X void fake_split(P p, size_t n){
    std::lock_guard<std::mutex> g(M);
    A &a = mem.at(p);
    if(n){ mem[p + n] = {a.n - n, nextId++}; a.n = n; }
    else{ const auto next = mem.find(p + a.n); a.n += next->second.n; mem.erase(next); }
}
// (the copies left out without work: where to, from where, how long. fake_meant: where the bytes at p were last to come from, p itself if they were copied)
struct LeftOut { P d; const char* s; size_t n; };
static std::mutex Lm;
static std::vector<LeftOut> leftOut;
static void copied(P d, const void* s, size_t n, bool done){
    std::lock_guard<std::mutex> g(Lm);
    for(size_t i = leftOut.size(); i-- > 0; ) if(d < leftOut[i].d + leftOut[i].n && leftOut[i].d < d + n) leftOut.erase(leftOut.begin() + (long)i);
    if(!done) leftOut.push_back({d, (const char*)s, n});
}
X const void* fake_meant(P p){
    std::lock_guard<std::mutex> g(Lm);
    for(const LeftOut &l : leftOut) if(p >= l.d && p < l.d + l.n) return l.s + (p - l.d);
    return (const void*)p;
}
static void pageableWaits(const void*, size_t);
// (without work only the tables, the small copies)
X R cuMemcpyHtoDAsync_v2(P d, const void* s, size_t n, void* q){ called(__func__); if(ended) return ended; if(gone(q)) return 400; if(!within(d, n)) return 1; note("copy to", n); pageableWaits(s, n); const int stops = stopCopy(q, {d, n}); if(stops == 1) return 999; placed(q, {d, n}, 0); if(exitAt > 0 && --exitAt == 0) pthread_exit(nullptr); settle(untilOf(q)); copies++; queue(q);
    if(q && late){ std::lock_guard<std::mutex> g(Q); Stream* const t = (Stream*)q; if(t->copies.empty()) waiting.push_back(t); t->copies.push_back({d, s, n}); return stops ? 999 : 0; }
    const bool now = works || n < 1u << 20;
    copied(d, s, n, now);
    if(now) std::memcpy((void*)d, s, n);
    return stops ? 999 : 0;
}
X R cuMemcpyDtoHAsync_v2(void* d, P s, size_t n, void* q){ called(__func__); if(ended) return ended; if(gone(q)) return 400; if(!within(s, n)) return 1; note("copy from", n); settle(untilOf(q)); queue(q); ends(q); std::memcpy(d, (void*)s, n); return 0; }
static std::atomic<long> slowCheck{0};
// (the next setting of GPU memory to 0xa5, as gpuroom.h's check of a first buffer does: takes ms; since when it does, and whether it is over)
static std::atomic<bool> checkStarted{false}, checkOver{false};
X int fake_checkstarted(){ return checkStarted; }
X int fake_checkover(){ return checkOver; }
X long fake_slowcheck(long ms){ return slowCheck.exchange(ms); }
static void slowCheckHere(){
    const long ms = slowCheck.exchange(0);
    if(!ms) return;
    checkStarted = true;
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    checkOver = true;
}
X R cuMemsetD8Async(P d, unsigned char v, size_t n, void* q){ called(__func__); if(ended) return ended; if(v == 0xa5) slowCheckHere(); if(gone(q)) return 400; if(!within(d, n)) return 1; if(stopsHere(q)) return 999; note("memset", n); placed(q, {d, n}, 0); settle(untilOf(q)); queue(q); ends(q); std::memset((void*)d, v, n); return 0; }
X R cuStreamSynchronize(void* s){ called(__func__);
    if(ended) return ended;
    if(gone(s)) return 400;
    driverCalls++;
    note("cuStreamSynchronize");
    settle(untilOf(s));
    ends(s);
    while(only && s && busy(((Stream*)s)->work)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return 0;
}
X R cuStreamQuery(void* s){ called(__func__); if(ended) return ended; { std::lock_guard<std::mutex> g(W); seenQueries += s == seenStream; } if(const R u = unsafe()) return u; if(timed && Clock::now() < (oneLine ? untilAny() : untilOf(s, true))) return 600; if(!gone(s)) ends(s); return gone(s) ? 400 : s && (busy(((Stream*)s)->work) || saysNot((Stream*)s)) ? 600 : 0; }
// (the next stream made takes a page of device memory, as a context's first does on some GPUs, and keeps it)
static std::atomic<bool> streamPage{false};
X void fake_streampage(int on){ streamPage = on != 0; }
X R cuStreamCreate(void** s, unsigned flags){ called(__func__); if(ended) return ended; note("cuStreamCreate"); if(const R u = unsafe()) return u; if(refusedMake(2)) return 2; if(streamPage.exchange(false)){ std::lock_guard<std::mutex> g(M); outside += 2u << 20; } { Stream* const t = new Stream; std::lock_guard<std::mutex> g(Q); streams.push_back(t); *s = t; } if(!(flags & 1)){ std::lock_guard<std::mutex> g(K); blocking.insert(*s); } return 0; }
struct E : Stream { Clock::time_point until; bool times = false, set = false; };    // (work: that before it on its stream; until: when that ends)
X R cuStreamWaitEvent(void* s, void* e, unsigned){ called(__func__); if(ended) return ended; if(gone(s) || gone(e)) return 400; note("cuStreamWaitEvent"); if(timed){ std::lock_guard<std::mutex> g(K); untils[s] = std::max(untils[s], ((E*)e)->until); } endsBefore(e); if(s && busy(((E*)e)->work)) queue(s, true); return 0; }
X R cuEventCreate(void** e, unsigned flags){ called(__func__); if(ended) return ended; note(flags & 2 ? "cuEventCreate" : "cuEventCreate timed"); if(!cur) noContext++; if(refusedMake(flags & 2 ? 1 : 0)) return 2; E* const x = new E; x->times = !(flags & 2); *e = x; eventsLeft++; return 0; }
X R cuEventRecord(void* e, void* s){ called(__func__); if(ended) return ended; if(gone(s) || gone(e)) return 400; if(stopsHere(s)) return 999; note("cuEventRecord"); { std::lock_guard<std::mutex> g(W); seenRecords += s == seenStream; } if(spoils(s)) return 901;
    ((E*)e)->until = std::max(Clock::now(), untilOf(s)); ((E*)e)->set = true; { std::lock_guard<std::mutex> g(Q); ((E*)e)->of = (Stream*)s; ((E*)e)->upTo = s ? ((Stream*)s)->copies.size() : 0; ((E*)e)->asked = false; } ((E*)e)->work = s ? ((Stream*)s)->work.load() : 0; return 0; }
X R cuEventSynchronize(void* e){ called(__func__); if(ended) return ended; settle(((E*)e)->until); endsBefore(e); return 0; }
X R cuEventQuery(void* e){ called(__func__);
    if(ended) return ended;
    hold();
    if(gone(e)) return 400;
    if(const R u = unsafe()) return u;
    E* const q = (E*)e;
    if(timed){ if(Clock::now() < q->until) return 600; settle(q->until); }
    if(!q->asked){
        q->asked = true;
        std::lock_guard<std::mutex> g(Q);
        if(q->of && q->of->done < q->upTo) return 600;
    }
    endsBefore(e);
    if(busy(q->work)) return 600;
    partSeen(q->of);
    return 0;
}
X R cuEventDestroy_v2(void*){ called(__func__); if(!cur){ noContext++; return 201; } eventsLeft--; return 0; }
X R cuEventElapsedTime(float* f, void* a, void* b){ called(__func__);
    const E *x = (E*)a, *y = (E*)b;
    if(const R u = unsafe()) return u;
    if(!x->times || !y->times || !x->set || !y->set) return 400;
    if(Clock::now() < x->until || Clock::now() < y->until) return 600;
    *f = std::chrono::duration<float, std::milli>(y->until - x->until).count();
    return 0;
}
// ---- Memory made apart from its addresses and mapped there, once or many times (built with FAKE_ROOM: as a driver that has these calls; without, as one that lacks
// them). A handle's bytes are a memory file's; pages of 2 MiB. Unlike a free, an unmapping waits for nothing: unmapsBusy counts those made while any stream still
// had work. refuse: the call after so many more is refused, with the code given, once
#include <sys/syscall.h>
struct Handle { int file; size_t n; long users; bool mapped; };
static std::map<int, Handle> handles;
static uint64_t mappedBytes(){ uint64_t t = 0; for(auto &h : handles) t += h.second.n; return t; }
#ifdef FAKE_ROOM
static std::map<P, size_t> ranges;
static int nextHandle = 1;
static std::atomic<long> unmapsBusy{0}, unmaps{0}, maps{0}, mapCalls{0};
static long refuseAfter = -1;
static int refuseCode = 2;
static P reserveAt = 0;
X long fake_unmapsbusy(){ return unmapsBusy.exchange(0); }
X long fake_unmaps(){ return unmaps.exchange(0); }
X long fake_maps(){ return maps.exchange(0); }
X long fake_mapcalls(){ return mapCalls.exchange(0); }
X void fake_refusemap(long after, int code){ std::lock_guard<std::mutex> g(M); refuseAfter = after; refuseCode = code; }
// (all the memory made so, and the addresses reserved)
X uint64_t fake_mappedbytes(){ std::lock_guard<std::mutex> g(M); return mappedBytes(); }
X long fake_ranges(){ std::lock_guard<std::mutex> g(M); return (long)ranges.size(); }
// (the next range is to begin here, where the addresses are free)
X void fake_reserveat(P p){ std::lock_guard<std::mutex> g(M); reserveAt = p; }
// (under M)
static int endedNow(){ return ended; }
// (the next memory made takes so long, as a process's first does on some cards: no lock of the driver's held)
static std::atomic<long> slowCreate{0};
// (whether that one has been waited for)
static std::atomic<bool> slowOver{false};
X int fake_slowover(){ return slowOver; }
X long fake_slowcreate(long ms){ return slowCreate.exchange(ms); }
static int refusedHere(){ mapCalls++; driverCalls++; return refuseAfter >= 0 && !refuseAfter-- ? refuseCode : 0; }
static const size_t Page = 2u << 20;
static void leave(const int h){ Handle &x = handles.at(h); if(--x.users) return; close(x.file); big -= x.n; handles.erase(h); }
struct Prop; struct Access;
X R cuMemGetAllocationGranularity(size_t* n, const Prop*, int){ called(__func__); if(ended) return ended; std::lock_guard<std::mutex> g(M); if(const int e = refusedHere()) return e; *n = Page; return 0; }
X R cuMemAddressReserve(P* p, size_t n, size_t, P, unsigned long long){ called(__func__);
    std::lock_guard<std::mutex> g(M);
    if(const int e = refusedHere()) return e;
    if(!n || n%Page) return 1;
    void* q = reserveAt ? mmap((void*)reserveAt, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0) : MAP_FAILED;
    reserveAt = 0;
    if(q == MAP_FAILED){
        char* const all = (char*)mmap(nullptr, n + Page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if((void*)all == MAP_FAILED) return 2;
        char* const at = (char*)(((uintptr_t)all + Page - 1)/Page*Page);
        if(at > all) munmap(all, (size_t)(at - all));
        if(at < all + Page) munmap(at + n, (size_t)(all + Page - at));
        q = at;
    }
    *p = (P)q;
    ranges[*p] = n;
    return 0;
}
X R cuMemAddressFree(P p, size_t n){ called(__func__);
    std::lock_guard<std::mutex> g(M);
    mapCalls++; driverCalls++;
    auto it = ranges.find(p);
    if(it == ranges.end() || it->second != n){ strays++; return 1; }
    auto m = mem.lower_bound(p);
    if(m != mem.end() && m->first < p + n){ strays++; return 1; }
    munmap((void*)p, n);
    ranges.erase(it);
    return 0;
}
X R cuMemCreate(P* h, size_t n, const Prop*, unsigned long long){ called(__func__);
    if(ended) return ended;
    note("cuMemCreate", n);
    if(const long ms = slowCreate.exchange(0)){ std::this_thread::sleep_for(std::chrono::milliseconds(ms)); slowOver = true; }
    std::lock_guard<std::mutex> g(M);
    if(const int e = refusedHere()) return e;
    if(!n || n%Page) return 1;
    if(outside + used() + n + kept > total){ refused++; return 2; }
    const int f = (int)syscall(SYS_memfd_create, "fake", 0u);
    if(f < 0 || ftruncate(f, (off_t)n)) return 2;
    handles[nextHandle] = {f, n, 1, false};
    big += n;
    *h = (P)nextHandle++;
    return 0;
}
X R cuMemRelease(P h){ called(__func__); std::lock_guard<std::mutex> g(M); mapCalls++; driverCalls++; if(!handles.count((int)h)){ strays++; return 1; } leave((int)h); return 0; }
X R cuMemMap(P p, size_t n, size_t off, P h, unsigned long long){ called(__func__);
    std::lock_guard<std::mutex> g(M);
    if(const int e = refusedHere()) return e;
    auto r = ranges.upper_bound(p);
    auto x = handles.find((int)h);
    if(r == ranges.begin() || x == handles.end() || n%Page || p%Page || off + n > x->second.n) return 1;
    --r;
    if(p + n > r->first + r->second) return 1;
    if(mmap((void*)p, n, PROT_NONE, MAP_SHARED | MAP_FIXED, x->second.file, (off_t)off) == MAP_FAILED) return 2;
    x->second.users++;
    // (counted as made once it is mapped: a piece taken and given back unmapped is none of the call's memory)
    if(!x->second.mapped){ x->second.mapped = true; allocs++; peak = used() > peak ? used() : peak; }
    maps++;
    A a;
    a.n = n;
    a.id = nextId++;
    a.handle = (int)h;
    mem[p] = a;
    return 0;
}
X R cuMemSetAccess(P p, size_t n, const Access*, size_t){ called(__func__); std::lock_guard<std::mutex> g(M); if(const int e = refusedHere()) return e; return mprotect((void*)p, n, PROT_READ | PROT_WRITE) ? 1 : 0; }
X R cuMemUnmap(P p, size_t n){ called(__func__);
    bool work = false;
    { std::lock_guard<std::mutex> g(Q); for(const Stream* s : streams) work = work || (s->born == resets && (busy(s->work) || s->done < s->copies.size())); }
    std::lock_guard<std::mutex> g(M);
    if(const int e = refusedHere()) return e;
    // (whole pieces)
    P at = p;
    for(auto m = mem.lower_bound(p); at < p + n && m != mem.end() && m->first == at && m->second.handle >= 0; ++m) at += m->second.n;
    if(at != p + n){ strays++; return 1; }
    unmapsBusy += work;
    unmaps++;
    mmap((void*)p, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    while(true){ auto m = mem.lower_bound(p); if(m == mem.end() || m->first >= p + n) break; const int h = m->second.handle; mem.erase(m); leave(h); }
    return 0;
}
#endif
#ifdef FAKE_START
// (what the library asks a driver for around a start of nvCOMP with little memory: the sign that the memory for kernels that print is there, which is a refusal to set the size of
// their buffer; a piece of memory as the start will take it; and a copy on the GPU. Only where a test is of that start: without these the library counts as on a driver that lacks them)
static std::atomic<int> sign{0};
static std::atomic<long> copyBusyUs{0};
static size_t printSize = 1u << 20;
X void fake_sign(int there){ sign = there; }
X void fake_copybusy(double ms){ copyBusyUs = (long)(1000*ms); }
X R cuCtxGetLimit(size_t* n, int){ called(__func__); *n = printSize; return 0; }
X R cuCtxSetLimit(int, size_t n){ called(__func__); if(sign) return 1; printSize = n; return 0; }
X R cuMemcpyDtoDAsync_v2(P d, P s, size_t n, void* q){ called(__func__); if(ended) return ended; if(gone(q)) return 400; if(!within(d, n) || !within(s, n)) return 1; note("copy within", n); settle(untilOf(q)); queue(q); ends(q); std::memmove((void*)d, (void*)s, n);
    if(copyBusyUs > 0) fake_kernel(q, 1e-3*(double)copyBusyUs, 0, 0, 0);
    return 0; }
// (a copy to the GPU from memory that is not pinned waits for all that is queued on any stream, as a driver may have it: how many there were)
static std::atomic<long> pageables{0};
X long fake_pageable(){ return pageables.exchange(0); }
static void pageableWaits(const void* p, const size_t n){
    { std::lock_guard<std::mutex> g(M); for(auto &x : pinned) if((const char*)p >= (const char*)x.first && (const char*)p + n <= (const char*)x.first + x.second.n) return; }
    pageables++;
    Clock::time_point t;
    { std::lock_guard<std::mutex> g(K); for(auto &x : untils) t = std::max(t, x.second); }
    settle(t);
}
#else
static void pageableWaits(const void*, size_t){}
#endif
struct Unit { uint64_t src, out; uint32_t slice, row0, col0, rows, cols, pitch, x, y; uint16_t samples, plane; uint8_t es, swap, predictor, pad[9]; };
static uint8_t* dataOf(const Unit &u, P dec, P host){ return (uint8_t*)((u.src >> 63) ? host + (u.src & ~(1ull << 63)) : dec + u.src); }
// (whether p to p + n lies in one allocation, on the device or pinned)
static bool readable(const P p, const uint64_t n){
    if(within(p, n)) return true;
    std::lock_guard<std::mutex> g(M);
    auto it = pinned.upper_bound((void*)p);
    return it != pinned.begin() && (--it, p + n <= (P)it->first + it->second.n);
}
// (whether a strip's data lie in memory there is; else it is counted, see fake_strays, and not read. whole: all of its last row too)
static bool there(const Unit &u, const P dec, const P host, const bool whole){
    if(!u.rows || !u.cols) return true;
    const uint64_t n = ((u.rows - 1ull)*u.pitch + (whole ? u.pitch : (uint64_t)u.cols*(u.plane == 0xFFFF ? u.samples : 1)))*u.es;
    if(readable((P)dataOf(u, dec, host), n)) return true;
    strays++;
    return false;
}
// (the decode buffer passed to a kernel, 0 for none: counted where the program does not hold it, although no strip may lie there)
static void given(const P dec){ if(dec && !within(dec, 1)) strays++; }
template<class T> static T sw(T v){ T r; for(size_t i = 0; i < sizeof(T); i++) ((uint8_t*)&r)[i] = ((uint8_t*)&v)[sizeof(T) - 1 - i]; return r; }
template<class T> static void place(void** a, bool flip){
    const Unit* us = *(const Unit**)a[0]; const uint32_t n = *(uint32_t*)a[1];
    for(uint32_t i = 0; i < n; i++){
        const Unit &u = us[i];
        if(!there(u, *(P*)a[2], *(P*)a[3], false)) continue;
        const T* src = (const T*)dataOf(u, *(P*)a[2], *(P*)a[3]); T* out = (T*)u.out;
        // (a GPU reads and writes elements only where they are aligned, and the CUDA context is lost otherwise)
        if((uint64_t)src % sizeof(T) || (uint64_t)out % sizeof(T)){ std::fprintf(stderr, "stand-in: a kernel's data are not aligned to their %zu bytes\n", sizeof(T)); std::abort(); }
        const bool s = u.swap && u.predictor == 1; const uint64_t S = u.samples; const uint32_t spp = u.plane == 0xFFFF ? S : 1;
        for(uint64_t r = 0; r < u.rows; r++) for(uint64_t c = 0; c < u.cols; c++) for(uint32_t k = 0; k < spp; k++){
            T v = src[r*u.pitch + c*spp + k]; if(s) v = sw(v);
            const uint64_t ch = u.plane == 0xFFFF ? k : u.plane, y = u.row0 + r, x = u.col0 + c;
            if(flip) out[y + (x + (ch + u.slice*S)*u.x)*u.y] = v;
            else out[(((uint64_t)u.slice*u.y + y)*u.x + x)*S + ch] = v;
        }
    }
}
template<class T> static void unpred(const Unit &u, uint8_t* b){
    const uint32_t spp = u.plane == 0xFFFF ? u.samples : 1;
    for(uint64_t r = 0; r < u.rows; r++){ T* p = (T*)b + r*u.pitch; if(u.swap) for(uint32_t k = 0; k < u.pitch; k++) p[k] = sw(p[k]); for(uint32_t k = spp; k < u.pitch; k++) p[k] = (T)(p[k] + p[k - spp]); }
}
// TIFF's LZW, a code after another; false for what the kernel leaves to the CPU (old-style codes, damaged strips)
static bool lzw(const uint8_t* in, const uint64_t n, uint8_t* out, const uint64_t cap, uint64_t &got){
    static thread_local uint32_t at[4096], len[4096];
    uint64_t bit = 0, o = 0; uint32_t next = 258, w = 9; int64_t prev = -1;
    got = 0;
    if(n < 2 || (!in[0] && (in[1] & 1))) return false;
    while(o < cap && bit + w <= 8*n){
        uint32_t v = 0;
        for(int i = 0; i < 4; i++) v = v << 8 | (bit/8 + i < n ? in[bit/8 + i] : 0);
        const uint32_t c = v >> (32 - w - bit%8) & ((1u << w) - 1);
        bit += w;
        if(c == 257) break;
        if(c == 256){ next = 258; w = 9; prev = -1; continue; }
        const uint64_t start = o;
        if(c < 256) out[o++] = (uint8_t)c;
        else{
            if(prev < 0 || c >= next || (next < 4096 && c == next)) return false;
            for(uint32_t i = 0; i < len[c] && o < cap; i++, o++) out[o] = out[at[c] + i];
        }
        // (the entry to come: this string and the next one's first byte, which follows it in the output)
        if(next < 4096){ at[next] = (uint32_t)start; len[next] = (uint32_t)(o - start) + 1; next++; }
        prev = c;
        if(next == 511 + 1) w = 10; else if(next == 1023 + 1) w = 11; else if(next == 2047 + 1) w = 12;
    }
    got = o;
    return o == cap;
}
// (for the check of nvCOMP's output: kernels.cu's ct_mark and ct_check. Marks outside the memory allocated count as frees of it do,
// see fake_strays; keys that an earlier part had, or none, count here)
static std::set<std::pair<uint64_t, uint64_t>> keysSeen;
static std::atomic<long> keysAgain{0};
X long fake_keysagain(){ return keysAgain.exchange(0); }
// (whether a mark at p lies inside the bytes asked for; else it is counted, and neither written nor read)
static bool inMemory(const uint64_t p){
    std::lock_guard<std::mutex> g(M);
    auto it = mem.upper_bound((P)p);
    if(it == mem.begin() || (--it, (uint64_t)it->first + it->second.n < p + 16)){ strays++; return false; }
    return true;
}
static bool mark(uint8_t* p, const uint64_t ka, const uint64_t kb, const uint32_t i, const bool write){
    uint8_t m[16];
    for(int k = 0; k < 2; k++){
        uint64_t v = (k ? kb : ka) + (i + 1ull)*0x9E3779B97F4A7C15ull;
        v = (v ^ (v >> 30))*0xBF58476D1CE4E5B9ull;
        v = (v ^ (v >> 27))*0x94D049BB133111EBull;
        v ^= v >> 31;
        std::memcpy(m + 8*k, &v, 8);
    }
    if(write) std::memcpy(p, m, 16);
    return !std::memcmp(p, m, 16);
}
// (so many launches from now on find memory, and the one after them none: once)
static std::atomic<long> launchesGood{-1};
X void fake_nolaunch(long after){ launchesGood = after; }
X R cuLaunchKernel(void* f, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void* q, void** a, void**){ called(__func__);
    if(ended) return ended;
    if(launchesGood >= 0 && !launchesGood--) return 2;
    if(stopsHere(q)) return 999;
    if(endsAfter > 0 && --endsAfter == 0){ ended = endsWith.load(); return 0; }
    if(gone(q) || ((F*)f)->born != resets) return 400;
    if(holdHere == 1) holdHere = 2;
    { const long k = launchAsked++; if(k >= launchFirst && k - launchFirst < launchCount) return 2; }
    const std::string &n = ((F*)f)->n;
    note(n.c_str());
    settle(untilOf(q));
    // (a look at the kernels' memory reads and writes nothing, and need not wait for any other work)
    if(!only || n != "ct_check" || *(uint32_t*)a[3]) queue(q);
    ends(q);
    if(n == "ct_lzw"){
        const uint64_t *in = *(const uint64_t**)a[0], *nin = *(const uint64_t**)a[1], *cap = *(const uint64_t**)a[2], *out = *(const uint64_t**)a[3];
        uint64_t* got = *(uint64_t**)a[4]; int* status = *(int**)a[5];
        for(uint32_t i = 0; i < *(uint32_t*)a[6]; i++){ got[i] = cap[i]; status[i] = works && !lzw((const uint8_t*)in[i], nin[i], (uint8_t*)out[i], cap[i], got[i]); }
        return 0;
    }
    if(!works && n != "ct_check"){ launches += n.rfind("ct_place_", 0) == 0 && *(uint32_t*)a[1] > 0; return 0; }
    if(n.rfind("ct_place_", 0) == 0){
        launches += *(uint32_t*)a[1] > 0;    // (not the launches over no elements)
        if(*(P*)a[4] && *(uint32_t*)*(P*)a[4]) return 0;     // (a part whose check failed)
        if(*(uint32_t*)a[1]) given(*(P*)a[2]);
        const bool flip = n[9] == 'f'; const int b = std::atoi(n.c_str() + 10);
        if(b == 8) place<uint8_t>(a, flip); else if(b == 16) place<uint16_t>(a, flip); else if(b == 32) place<uint32_t>(a, flip); else place<uint64_t>(a, flip);
        return 0;
    }
    if(n == "ct_unpredict"){
        const Unit* us = *(const Unit**)a[0]; const uint32_t* l = *(const uint32_t**)a[1]; const uint32_t c = *(P*)a[5] && *(uint32_t*)*(P*)a[5] ? 0 : *(uint32_t*)a[2];
        if(c) given(*(P*)a[3]);
        for(uint32_t i = 0; i < c; i++){ const Unit &u = us[l[i]]; if(!there(u, *(P*)a[3], *(P*)a[4], true)) continue; uint8_t* d = dataOf(u, *(P*)a[3], *(P*)a[4]);
            if(u.es == 1) unpred<uint8_t>(u, d); else if(u.es == 2) unpred<uint16_t>(u, d); else if(u.es == 4) unpred<uint32_t>(u, d); else unpred<uint64_t>(u, d); }
        return 0;
    }
    if(n == "ct_mark"){
        // (the small frames of the library's own beside a part's zstd strips, in the last places of zstd's: one input for all of them, 16 bytes each. Their
        // rooms are looked at by themselves: where the part's front is, one after the other with a mark's room between)
        {
            const uint64_t *out = *(const uint64_t**)a[0], *size = *(const uint64_t**)a[1], *in = size - 2*(uint64_t)(out - size);
            const uint32_t all = *(uint32_t*)a[2];
            uint32_t from = 0, to = 0;
            for(uint32_t i = 0; i + 1 < all && !to; i++) if(size[i] == 16 && size[i + 1] == 16 && in[i] == in[i + 1]) for(from = i, to = i + 1; to < all && size[to] == 16 && in[to] == in[from]; ) to++;
            for(uint32_t i = from; i + 1 < to; i++) if(out[i + 1] - out[i] != 32) wrong("the small frames' rooms not one after the other");
            if(to) placed(q, {out[from], out[to - 1] + 32 - out[from]}, 0);
            uint64_t first = ~(uint64_t)0;
            for(uint32_t i = 0; i < all; i++) if(i < from || i >= to) first = std::min(first, out[i]);
            if(first != ~(uint64_t)0) placed(q, {first, (size_t)(*(uint64_t*)a[3] + 16 - first)}, 1);
        }
        const uint64_t *out = *(const uint64_t**)a[0], *size = *(const uint64_t**)a[1], ka = *(uint64_t*)a[4], kb = *(uint64_t*)a[5];
        { std::lock_guard<std::mutex> g(M); if(!ka || !kb || !keysSeen.insert({ka, kb}).second) keysAgain++; }
        for(uint32_t i = 0; i < *(uint32_t*)a[2]; i++) if(inMemory(out[i] + size[i])) mark((uint8_t*)(out[i] + size[i]), ka, kb, i, true);
        if(inMemory(*(uint64_t*)a[3])) mark((uint8_t*)*(uint64_t*)a[3], ka, kb, 0xFFFFFFFFu, true);
        return 0;
    }
    if(n == "ct_adler"){
        const uint8_t **in = *(const uint8_t***)a[0], **out = *(const uint8_t***)a[3]; const uint64_t *nin = *(const uint64_t**)a[1], *room = *(const uint64_t**)a[2], *nout = *(const uint64_t**)a[6];
        for(uint32_t i = 0; i < *(uint32_t*)a[4]; i++){
            if(nout[i] > room[i]) continue;
            uint32_t s1 = 1, s2 = 0; const uint8_t* w = in[i] + nin[i];
            for(uint64_t k = 0; k < nout[i]; ){ for(const uint64_t e = std::min<uint64_t>(nout[i], k + 5552); k < e; k++){ s1 += out[i][k]; s2 += s1; } s1 %= 65521; s2 %= 65521; }
            if((s2 << 16 | s1) != ((uint32_t)w[0] << 24 | (uint32_t)w[1] << 16 | (uint32_t)w[2] << 8 | w[3])) ++**(uint32_t**)a[5];
        }
        return 0;
    }
    if(n == "ct_check"){
        partChecked(q);
        const int* s = *(const int**)a[0]; const uint64_t *g = *(const uint64_t**)a[1], *w = *(const uint64_t**)a[2]; uint32_t *bad = *(uint32_t**)a[4], *first = *(uint32_t**)a[5];
        const uint64_t *out = *(const uint64_t**)a[6], ka = *(uint64_t*)a[9], kb = *(uint64_t*)a[10], *least = *(const uint64_t**)a[11]; const uint32_t marked = works ? *(uint32_t*)a[7] : 0;     // (without work nothing was marked, and the big copies are not made either: what least holds is not known)
        for(uint32_t i = 0; i < *(uint32_t*)a[3]; i++)
            if(s[i] || (works && g[i] < least[i]) || g[i] > w[i] || (i < marked && inMemory(out[i] + w[i]) && !mark((uint8_t*)(out[i] + w[i]), ka, kb, i, false))){ ++*bad; if(i < *first) *first = i; if(i < marked && s[i] != -1 && g[i] > *(uint64_t*)a[8] - out[i]) *bad |= 0x80000000u; }
        if(marked && inMemory(*(uint64_t*)a[8]) && !mark((uint8_t*)*(uint64_t*)a[8], ka, kb, 0xFFFFFFFFu, false)) *bad |= 0x80000000u;
        return 0;
    }
    if(std::getenv("FAKE_LOUD")) std::fprintf(stderr, "stand-in: kernel %s does nothing\n", n.c_str());
    return 0;
}
