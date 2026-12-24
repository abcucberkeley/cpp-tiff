// The thread that asks the caller for GPU memory (src/gpu/lender_form.h), every way out of it, and its caller's thread's CUDA context;
// no GPU and no driver. The last line says what a question costs. (Where a thread that is ended from outside does not unwind, on
// macOS and Windows, those two ways are left out: GPU reads are for Linux.)
#include "gpureadtiff.h"
#include "gpu/lender_form.h"
#include <cstddef>
#include <cstdio>
#include <chrono>
#include <pthread.h>
#include <algorithm>
#include <atomic>
#include <vector>
#include <new>
#include <initializer_list>
// (the struct with all its places still reserved)
struct Old { void* base = nullptr; uint64_t bytes = 0; bool keep = false; uint64_t needed = 0, used = 0; bool a = false, b = false, c = false, d = false, e = false, f = false; uint64_t least = 0; double pinning = 0; uint64_t reserved[6] = {}; };
static_assert(sizeof(Old) == sizeof(GpuTiffScratch), "same size");
static_assert(offsetof(GpuTiffScratch, lender) == offsetof(Old, reserved), "the first reserved place");
typedef GpuTiffScratch S;
static_assert(sizeof(S::Lender) == 104 && S::LenderLeast == 104 && offsetof(S::Lender, when) == 40 && offsetof(S::Lender, state) == 48 && offsetof(S::Lender, claim) == 96, "Lender's layout");
static bool &insideQuestion(){ static thread_local bool in = false; return in; }
static_assert(sizeof(S::Need) == 80 && offsetof(S::Need, restReads) == 56 && offsetof(S::Need, onlyLook) == 64 && offsetof(S::Need, zeroMs) == 72, "Need's layout");
typedef LenderThread<S, insideQuestion> Asker;
#if defined(__linux__) && defined(__GLIBC__)
static cpu_set_t cpus(){ cpu_set_t s; CPU_ZERO(&s); sched_getaffinity(0, sizeof s, &s); return s; }
static bool sameCpus(const cpu_set_t &a, const cpu_set_t &b){ return CPU_EQUAL(&a, &b); }
#else
struct cpu_set_t {}; static cpu_set_t cpus(){ return {}; } static bool sameCpus(const cpu_set_t&, const cpu_set_t&){ return true; }
#endif
// (the CPUs that the asking thread has in its caller's functions, and which thread it is)
static cpu_set_t inside; static std::thread::id asker; static std::vector<std::thread::id> askers;
#ifdef __linux__
static const bool unwinds = true;
#else
static const bool unwinds = false;
#endif
static int how = 0, backs = 0, bad = 0; static uint64_t lastState = 0; static void* seen = nullptr;
static void*& current(){ static thread_local void* c = nullptr; return c; }   // (as cuCtxGetCurrent: one for each thread)
static bool inLend = false, inBack = false; static uint64_t asks = 0, claimSeen = 0; static bool cleared = false;
static S::Lender* lent = nullptr;
static uint64_t lend(void*, const S::Need* n, S::Piece* p){
    asks++; cleared = true; for(int i = 0; i < 8; i++) cleared = cleared && !p[i].base && !p[i].bytes;
    inLend = insideQuestion(); seen = n->callerContext; inside = cpus(); asker = std::this_thread::get_id(); askers.push_back(asker);
    if(how == 1) throw 5;
    if(how == 2) pthread_exit(nullptr);
    if(how == 3) return 0;
    if(how == 9){ lent->reason = S::Unread; how = 0; return 0; }
    p[0] = {(void*)64, n->offers[0].bytes};
    return how == 8 ? 9 : 1;
}
static uint64_t lastReason = 0;
static void back(void*, uint64_t s, uint64_t why){ backs++; inBack = insideQuestion(); claimSeen = lent ? lent->claim.load() : 0; lastState = s; lastReason = why; inside = cpus(); askers.push_back(std::this_thread::get_id()); if(how == 4) throw 6; if(how == 5) pthread_exit(nullptr); }
#define CHECK(x) do{ if(!(x)){ bad++; std::printf("FAILED line %d: %s\n", __LINE__, #x); } }while(0)
int main(){
    // (before any question: the caller's CPUs, which none may change)
    const cpu_set_t own = cpus();
    for(how = 0; how < 6; how++){
        if((how == 2 || how == 5) && !unwinds) continue;
        S::Lender l; l.lend = lend; l.back = back; backs = 0;
        S::Need n{}; const S::Offer o{4096, 1, 1}; n.size = sizeof n; n.offers = &o; n.count = 1; S::Piece p[8];
        bool returned = true; uint64_t got;
        { Asker t(l, []{}); got = t.lend(n, p); if(got) returned = t.back(S::Used, 0); }
        CHECK(inLend && !insideQuestion());
        if(how == 0) CHECK(got == 1 && backs == 1 && returned && inBack && p[0].bytes == 4096);   // (Inside() in back too)
        if(how == 1) CHECK(got == 0 && backs == 0 && l.reason == S::Threw);
        if(how == 2) CHECK(got == 0 && backs == 0 && l.reason == S::Threw);
        if(how == 3) CHECK(got == 0 && backs == 0 && l.reason == S::NoReason);
        if(how >= 4) CHECK(got == 1 && backs == 1 && !returned && l.reason == S::Threw);
        if(backs) CHECK(lastState == S::Used);
    }
    const S::Offer one{4096, 1, 1};
    {   // what runs before the question throws: nothing asked, nothing back, and the process lives
        how = 6; backs = 0; inLend = false; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; uint64_t got;
        { Asker t(l, []{ throw 7; }); got = t.lend(n, p); }
        CHECK(got == 0 && backs == 0 && !inLend && l.reason == S::Threw);
    }
    // Pieces out whose holder ends by an exception go back once: unused before claim, or if their lender has taken them back; after claim
    // as in use
    for(const int touched : {0, 1, 2}){
        how = 7; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; bool caught = false;
        try{
            Asker t(l, []{});
            if(t.lend(n, p)){
                if(touched == 1) CHECK(t.claim());
                uint64_t was = S::Untouched;
                if(touched == 2) CHECK(l.claim.compare_exchange_strong(was, S::TakenByLender) && !t.claim());
                throw std::bad_alloc();
            }
        }
        catch(const std::bad_alloc&){ caught = true; }
        CHECK(caught && backs == 1 && lastState == (touched == 1 ? S::MayRun : S::Unused) && l.state == lastState && l.reason == S::Threw);
    }
    {   // the library and the lender both want the pieces: one of them wins, whichever comes first, and for good
        how = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        Asker t(l, []{});
        for(int i = 0; i < 2000; i++){
            backs = 0;
            CHECK(t.lend(n, p) == 1 && l.claim.load() == S::Untouched);
            std::atomic<int> at{0}; bool keeper = false;
            std::thread k([&]{ at++; while(at.load() < 2){} uint64_t was = S::Untouched; keeper = l.claim.compare_exchange_strong(was, S::TakenByLender); });
            at++; while(at.load() < 2){}
            for(std::atomic<int> spin{0}; spin.load() < i % 40; spin++){}
            const bool mine = t.claim();
            k.join();
            CHECK(mine != keeper && t.claim() == mine);
            CHECK(t.back(mine ? S::Used : S::Unused, mine ? S::NoReason : S::TakenBack) && backs == 1);
        }
    }
    {   // a question that only looks leaves nothing out; one answered Unread is put again; all on one thread, which has its caller's CPUs in
        // each, and whose caller keeps its own. What the library runs before the first is run once
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; lent = &l; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; int begun = 0;
        askers.clear();
        {
            Asker t(l, [&]{ begun++; });
            n.onlyLook = 1;
            CHECK(t.lend(n, p) == 1 && backs == 0 && sameCpus(inside, own) && sameCpus(cpus(), own));
            n.onlyLook = 0; how = 9;
            CHECK(t.lend(n, p) == 0 && l.reason == S::Unread && backs == 0 && sameCpus(inside, own) && sameCpus(cpus(), own));
            CHECK(t.lend(n, p) == 1 && l.reason == S::NoReason && t.claim() && sameCpus(inside, own));
            inside = cpu_set_t();
            CHECK(t.back(S::Used, 0) && backs == 1 && sameCpus(inside, own) && sameCpus(cpus(), own));
            n.onlyLook = 1; how = 8;
            CHECK(t.lend(n, p) == 0 && l.reason == S::Threw && backs == 1);
        }
        CHECK(backs == 1 && begun == 1 && askers.size() == 5 && std::count(askers.begin(), askers.end(), askers[0]) == 5);
        lent = nullptr;
    }
    {   // with nothing out the pieces are nobody's to claim, and giving them back once more does not reach the lender
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        {
            Asker t(l, []{});
            CHECK(!t.claim() && t.back(S::Used, 0) && backs == 0);
            n.onlyLook = 1; CHECK(t.lend(n, p) == 1 && !t.claim() && t.back(S::Used, 0) && backs == 0); n.onlyLook = 0;
            how = 3; CHECK(t.lend(n, p) == 0 && !t.claim() && t.back(S::Unused, 0) && backs == 0);
            how = 0; CHECK(t.lend(n, p) == 1 && t.claim() && t.claim() && t.back(S::Used, 0) && backs == 1);
            CHECK(!t.claim() && t.back(S::MayRun, 0) && backs == 1 && lastState == S::Used);
            CHECK(t.lend(n, p) == 1 && t.claim() && t.back(S::Used, 0) && backs == 2);
        }
        CHECK(backs == 2);
    }
    {   // what runs before the question throws once: the next question runs it again
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; int begun = 0;
        { Asker t(l, [&]{ if(!begun++) throw 7; }); CHECK(t.lend(n, p) == 0 && l.reason == S::Threw && t.lend(n, p) == 1 && t.back(S::Used, 0)); }
        CHECK(begun == 2 && backs == 1);
    }
    for(const int h : {4, 5}){   // back throws, or its thread is ended there: the pieces may still be in use, so nothing more is asked, and claim stays
        if(h == 5 && !unwinds) continue;
        how = h; backs = 0; asks = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        {
            Asker t(l, []{});
            CHECK(t.lend(n, p) == 1 && t.claim() && !t.back(S::Used, 0) && l.reason == S::Threw);
            how = 0; l.reason = S::NoReason;
            CHECK(t.lend(n, p) == 0 && l.reason == S::Threw && asks == 1 && l.claim.load() == S::InUse && !t.claim() && t.back(S::Used, 0));
        }
        CHECK(backs == 1);
    }
    {   // a question with pieces still out: not asked, and the pieces stay the read's; no lender can take them meanwhile
        how = 0; backs = 0; asks = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        {
            Asker t(l, []{});
            CHECK(t.lend(n, p) == 1 && t.claim() && t.lend(n, p) == 0 && l.reason == S::Threw && asks == 1);
            uint64_t was = S::Untouched;
            CHECK(!l.claim.compare_exchange_strong(was, S::TakenByLender) && was == S::InUse && t.back(S::Used, 0) && backs == 1);
            CHECK(t.lend(n, p) == 1 && asks == 2 && t.back(S::Unused, 0));
        }
        CHECK(backs == 2);
    }
    if(unwinds){   // lend's thread ended from outside: nothing more is asked in this call
        how = 2; backs = 0; asks = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        { Asker t(l, []{}); CHECK(t.lend(n, p) == 0 && l.reason == S::Threw); how = 0; l.reason = S::NoReason; l.claim.store(S::InUse); CHECK(t.lend(n, p) == 0 && l.reason == S::Threw && asks == 1 && l.claim.load() == S::InUse); }
        CHECK(backs == 0);
    }
    {   // the pieces' places are cleared before each question; and pieces claimed, looked at and not used go back as unused with claim InUse:
        // back must return them, since only TakenByLender says that nothing is left
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; lent = &l; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        for(S::Piece &q : p){ q.base = (void*)8; q.bytes = 9; }
        {
            Asker t(l, []{});
            CHECK(t.lend(n, p) == 1 && cleared && t.claim() && t.back(S::Unused, S::TooSmall) && claimSeen == S::InUse && lastReason == S::TooSmall);
            CHECK(t.lend(n, p) == 1 && cleared && t.back(S::Unused, S::NoRoom) && claimSeen == S::Untouched);
        }
        CHECK(backs == 2); lent = nullptr;
    }
    {   // nothing to run before the first question
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        { Asker t(l, nullptr); CHECK(t.lend(n, p) == 1 && t.back(S::Used, 0)); }
        CHECK(backs == 1);
    }
    {   // an answer that names no offer
        how = 8; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; uint64_t got;
        { Asker t(l, []{}); got = t.lend(n, p); }
        CHECK(got == 0 && backs == 1 && lastState == S::Unused && l.reason == S::Threw);
    }
    for(const bool handedOver : {false, true}){   // a read handed to another thread at the library's entry, as in a forked child
        how = 0; S::Lender l; l.lend = lend; l.back = back; void* const own = (void*)0x51; current() = own;
        const auto entry = [&]{
            const auto at = []{ return current(); };
            const CallerFacts facts = CallerFacts::here(at);
            const auto read = [&]{ S::Need n{}; n.offers = &one; n.count = 1; n.callerContext = facts.context; S::Piece p[8]; Asker t(l, []{}); if(t.lend(n, p)) t.back(S::Used, 0); };
            if(handedOver) std::thread(read).join(); else read();
        };
        entry();
        CHECK(seen == own);
        current() = nullptr;
    }
    how = 0;
    std::vector<double> us;
    for(int i = 0; i < 3000; i++){
        S::Lender l; l.lend = lend; l.back = back; S::Need n{}; S::Piece p[8]; const S::Offer o{1, 1, 1}; n.offers = &o; n.count = 1;
        const auto t0 = std::chrono::steady_clock::now();
        { Asker t(l, []{}); if(t.lend(n, p)) t.back(S::Used, 0); }
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t0).count());
    }
    std::sort(us.begin(), us.end());
    std::printf("%s; thread, question and return: median %.0f us, 95 %% %.0f us\n", bad ? "FAILED" : "all ways out ok", us[1500], us[2850]);
    return bad;
}
