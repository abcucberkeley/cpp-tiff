// A GPU read that is short of GPU memory and may ask its caller for some (GpuTiffScratch::Lender): what the call keeps of it. Part of
// gpureadtiff.cpp, which alone includes it (behind lender_form.h, with hidden names).
#ifndef CPPTIFF_LENDASK_H
#define CPPTIFF_LENDASK_H

namespace {
// The events that a read records on its caller's stream. They belong to the call: in the context another thread's read would record them on
// its own stream, before this one's slots have waited for them. now: the one that everything waits for. For a read that may ask its caller it
// is recorded as soon as the call is counted in its context (recorded; else with its slots' setup, as for any other read), and so begins with
// the call: whether the program's work on that stream is done is asked of it alone, never of the stream (on a blocking stream cuStreamQuery
// says that nothing is there while the default stream works, and an event there waits for that). partner: recorded at the same moment on a
// stream of the library's own, where nothing is, which with now tells how long that work went on. second: for the read that is given a block,
// recorded behind the question. They go once everything else of the call has: the destructor makes the context current itself
struct CallerEvents {
    const Api* a = nullptr;
    CUcontext ctx = nullptr;
    CUevent now = nullptr, first = nullptr, partner = nullptr, second = nullptr;
    bool recorded = false, timed = false;
    std::chrono::steady_clock::time_point at;
    CallerEvents() = default;
    CallerEvents(const CallerEvents&) = delete;
    CallerEvents& operator=(const CallerEvents&) = delete;
    ~CallerEvents(){
        if(!a || (!now && !first && !partner && !second)) return;
        const CaptureRelaxed relaxed(a);
        const CtxScope scope(a, ctx);
        const CUevent all[4] = {now, first, partner, second};
        for(int i = 0; i < 4; i++){
            bool gone = !all[i];
            for(int j = 0; j < i; j++) gone = gone || all[j] == all[i];
            if(!gone) a->cuEventDestroy(all[i]);
        }
    }
    // An event, or null where the driver has none: nothing is freed for it, and it is no error
    CUevent make(const bool timing) const {
        CUevent e = nullptr;
        return a->cuEventCreate(&e, timing ? 0 : 2 /* CU_EVENT_DISABLE_TIMING */) ? nullptr : e;
    }
    // now recorded on the caller's stream s; beside: the stream for its partner, null for none. Where the driver refuses, the read records now
    // with its slots' setup, and asks nobody (recorded stays false)
    void begin(const Api* api, const CUcontext c, const CUstream s, const CUstream beside){
        a = api;
        ctx = c;
        now = make(beside != nullptr);
        if(!now) return;
        if(beside){
            partner = make(true);
            if(!partner) return;
            timed = !a->cuEventRecord(partner, beside);
        }
        if(a->cuEventRecord(now, s)) return;
        first = now;
        recorded = true;
        at = std::chrono::steady_clock::now();
    }
    // How long the program's work went on after the call began, in ms, once both events are done; below 0: not known
    double busyMs() const {
        float ms = 0;
        if(!timed || !first || a->cuEventQuery(first) || a->cuEventQuery(partner) || a->cuEventElapsedTime(&ms, partner, first)) return -1;
        return std::max(0.0, (double)ms);
    }
};

// Whether a read waited for the storage of its files, as its threads saw it, and what opening them took. A read that did teaches nothing: its
// time is the storage's. The signs: a thread gave up its CPU while it read, or blocks were read in for it from storage (threadWaits). (Not the
// time of its reads: one of a file that is not in memory and hardly waits takes twice as long all the same.) In a memory folder only the
// second counts: tmpfs locks each page while it is read, so that threads that read one page at once, as of a directory or where two strips
// meet, wait some us for each other: with 16 threads in every read
struct StorageSeen {
    bool on = false;                                 // (the time that opening takes is seen)
    // (and the waits, which takes system calls for each file and part: only in the 32 reads of the process after one that was short of memory, from
    // the first that asks on. So reads that have room make none of them for long, and a read that asks after more than 32 of them, whose waits are not known, teaches nothing. For tests, CPPTIFF_GPU_TEST_FAIL=waits:0, from the first)
    bool counts = false;
    static std::atomic<int> &left(){ static std::atomic<int> n{0}; return n; }     // (how many reads are still to look)
    static void met(){ left().store(32, std::memory_order_relaxed); }
    static void shortOne(){ if(left().load(std::memory_order_relaxed)) met(); }
    void start(){
        on = true;
        std::atomic<int> &l = left();
        int n = l.load(std::memory_order_relaxed);
        while(n > 0 && !l.compare_exchange_weak(n, n - 1, std::memory_order_relaxed)){}
        counts = n > 0 || testHook("waits", 0);
    }
    std::atomic<bool> slept{false}, readIn{false};
    bool inMemory = false;                           // (all its files lie in memory folders: looked at only where a thread slept)
    std::atomic<int64_t> openNs{0};
    static ThreadWaits now(){
        ThreadWaits w = threadWaits();
        if(testHook("sleepcount", 0)) w.sleeps = 0;
        return w;
    }
    bool waited() const { return readIn || (slept && !inMemory); }
    // A thread's share of the work, from here to end() or its own end: before a loop's barrier, where threads sleep. Files opened in it count apart
    struct Share {
        StorageSeen* const of;
        OpenMeter meter;
        ThreadWaits before;
        bool open, begun = false;
        // (later: from begin() on)
        explicit Share(StorageSeen &s, const bool later = false) : of(s.on ? &s : nullptr), meter(s.on, s.counts), open(s.on) { if(!later) begin(); }
        void begin(){
            if(!open || begun) return;
            begun = true;
            if(of->counts) meter.from = (before = now()).sleeps;
        }
        void end(){
            if(!open || !begun) return;
            open = false;
            const ThreadWaits after = of->counts ? now() : before;
            if(of->counts && (before.sleeps < 0 || after.sleeps < 0 || after.sleeps - before.sleeps > meter.sleeps)) of->slept.store(true, std::memory_order_relaxed);
            if(after.blocks > before.blocks || testHook("readin", 0)) of->readIn.store(true, std::memory_order_relaxed);
            of->openNs.fetch_add((int64_t)(1e9*meter.seconds), std::memory_order_relaxed);
        }
        ~Share(){ end(); }
    };
    // Whether the system counts a thread's waits here: looked at once a process, by a wait of its own. Where it does not (Windows, some
    // containers) no read teaches
    static bool counted(){
        static std::atomic<int> known{0};
        if(!known.load()){
#ifdef __linux__
            const long from = now().sleeps;
            const struct timespec t = {0, 100000};
            nanosleep(&t, nullptr);
            const long to = now().sleeps;
            known.store(from >= 0 && to > from ? 1 : 2);
#else
            known.store(2);
#endif
        }
        return known.load() == 1;
    }
};

// The frees at the end of a read whose block is still out: made only once the block is back, while the call still counts as under way and its
// capture mode is relaxed. Nothing may be freed before: a free waits for other work of the context, which may wait for the lender
struct AfterBack {
    const Api* a = nullptr;
    CUcontext ctx = nullptr;
    Ctx* c = nullptr;
    std::vector<uint64_t> dev, host;
    bool hostRoute = false, changed = false, idle = false;
    uint64_t hostKeep = 0;
    CallInFlight* ending = nullptr;
    AfterBack() = default;
    AfterBack(const AfterBack&) = delete;
    AfterBack& operator=(const AfterBack&) = delete;
    ~AfterBack(){
        if(!c) return;
        const CtxScope scope(a, ctx);
        try{ freeOrKeep(a, *c, dev, host, hostRoute, hostKeep, changed, idle, ending, true); }
        catch(...){}
    }
};

// What a read with a lender does and notes, from its entry on: made in readRun, outside the read itself
struct Lending {
    GpuTiffScratch::Lender* who = nullptr;    // (null: the read asks nobody)
    // (always: wherever there is an offer, whatever the forecast says. noPause: however long ago the last question in vain was, for tests, borrow:1; a
    // lender of CPPTIFF_GPU_LEND=1 waits as any other: a program whose allocator has nothing idle would else pay for the question at each short read)
    bool always = false, noPause = false;
    // (atOnce: the lender of CPPTIFF_GPU_LEND=1, asked by any read that is short. second: this is the call's second run, after one that failed in
    // a block: it asks nobody, and goes by the first one's events on the caller's stream)
    bool atOnce = false, second = false;
    // The block. given: the lender gave one; used: work of the read may have been queued in it; mayRun: work of the read may still run
    // as its body ends; gaveBack: it is back. decoded: the read's bytes, by which questions in vain pause
    bool given = false, used = false, mayRun = false, gaveBack = false;
    double decoded = 0;
    bool out() const { return given && !gaveBack; }
    // (not 0: a pause has ended and this is the one read that asks, see LendKept::mayAsk. Let go also where the read fails)
    int64_t asksForAll = 0;
    void answerIsThere(){ if(asksForAll) c->lend.settled(who->kind, decoded, asksForAll); }
    ~Lending(){ answerIsThere(); }
    // The block given back, once, on whichever way the read ends
    void back(const uint64_t state, const uint64_t reason){
        if(!out()) return;
        lookAtLocks("back");
        gaveBack = true;
        const auto t = std::chrono::steady_clock::now();
        who->state = state;
        who->reason = reason;
        thread->back(state, reason);
        const double took = 1e3*std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        who->backMs += took;
        if(!c) return;
        if(state == GpuTiffScratch::Used){ answerIsThere(); c->lend.borrowed(who->kind, decoded); }
        else{
            answered = NoBlock;
            // (a block given back after the question, unused all the same)
            got = false;
            if(!asking){ tookMs += took; bookVain(); }
        }
    }
    // The question, from where a read whose question is put off goes its own way (asking, from from on) to where this one does (asked no more): all that
    // it did only because it asked, also the end of the lender's thread and, where a block was too small, its own parts laid out anew. In vain: that
    // is what the pause goes by, and it is in the account of what borrowing may cost, see foundNothing
    enum Vain { NotVain, NoBlock, OthersRan, Unread };
    Vain answered = NotVain;
    bool asking = false;
    std::chrono::steady_clock::time_point from;
    void askedAll(){
        if(!asking) return;
        asking = false;
        if(out()) return;
        if(!goesOn) thread.reset();
        const double ms = 1e3*std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
        questionMs = askedBefore + ms;
        tookMs = ms;
        if(answered != NotVain) bookVain();
    }
    // (a read that asks for each part by itself: each question is booked by itself, and the lender's thread is one for all of them)
    bool goesOn = false;
    double askedBefore = 0;
    // (failedMs: from the call's begin to the end of a run that failed in a block and is made again; what this call has put into the account of what borrowing may cost, and booked: said by say)
    double failedMs = 0, bookedMs = 0;
    std::string booked;
    void asksAgain(){
        if(asking) return;
        asking = true;
        askedBefore = questionMs;
        askedMs += cost();
        askedOwnMs += ownCost();
        notOwnBefore = notOwn();
        tookMs = readMs = 0;
        got = false;
        askedAt = at(std::chrono::steady_clock::now());
        from = std::chrono::steady_clock::now();
    }
    // (neither the program's threads nor a piece that waits for the strips says that there is no memory)
    Vain refusedBy() const { return who->reason == GpuTiffScratch::OthersRun ? OthersRan : who->reason == GpuTiffScratch::Unread ? Unread : NoBlock; }
    void bookVain(){
        answerIsThere();
        const double ms = costMs = cost();
        ownMs = ownCost();
        // (of a read that asks for each part, all that its askings cost: the first, whose answer was Unread, is in no account yet, and nobody is asked again after this. Where parts ran in
        // a block, only this one, see lentParts)
        const double all = lentParts ? ms : askedMs + ms, allOwn = lentParts ? ownMs : askedOwnMs + ownMs;
        if(answered == OthersRan) c->lend.othersRun(who->kind, decoded, allOwn, all);
        else if(answered == Unread) c->lend.otherAnswer(who->kind, decoded);
        else c->lend.inVain(who->kind, decoded, allOwn, all, std::chrono::duration_cast<std::chrono::nanoseconds>(from.time_since_epoch()).count());
        // (a run in the block that failed, as the block goes back: all of it was lost, its questions among it, those booked already not again. The second run is told nowhere)
        const double lost = failedMs > 0 ? std::max(0.0, failedMs - bookedMs) : lentParts ? 0 : all;
        if(asked && lost > 0){
            cpptiff_forecast::foundNothing(c->lend.zstd, lost);
            bookedMs += lost;
            char b[64];
            std::snprintf(b, sizeof b, " %s %.3f", failedMs > 0 ? "run" : "question", lost);
            booked += b;
            if(failedMs > 0){ std::snprintf(b, sizeof b, " (first run %.3f)", failedMs); booked += b; }
        }
        answered = NotVain;
    }
    // (nvCOMP not started here: whether it may be started as this read ends, so that later ones can borrow, the offers it would have made, and the parts of the first, see
    // lateStart. trial: it was so started, and a loan is on trial; onTrial: this read had one)
    bool toStart = false, trial = false, onTrial = false;
    std::vector<GpuTiffScratch::Offer> wanted;
    double earlyBytes = 0;    // (its image's, where too little time was spent in such reads for a start: it asked nothing, see LateAccount::tooEarly)
    uint64_t wantedParts = 1;
    // What such a read took goes into the account of that start: a loan on trial by the time it took beyond what the forecast said of the way by the CPU, whether or not it taught
    // anything; and each that did (taught) as it was told, less how long it stood still behind the program's work
    void bookLate(const bool taught){
        namespace f = cpptiff_forecast;
        if(!c || !(asked || earlyBytes > 0) || endMs < 0) return;
        const bool lent = went == f::Borrow;
        const int64_t fixed = earlyBytes > 0 && testHookNumber("fixzero", 0) ? 1000*(int64_t)testHookNumber("fixzero", 0) : c->lend.zstd.fixedUs[lent].load();
        const double ms = fixed >= 0 ? 1e-3*(double)fixed : endMs - makingMs - 1e-6*(double)storage.openNs.load()/std::max(1, threads);
        if(earlyBytes > 0) return c->lend.late.early(earlyBytes, ms);
        if(onTrial){
            c->lend.late.loan(answer, ms);
            c->lend.lent.fetch_add(1);
        }
        if(!taught || !answer.counts) return;
        const auto at = [&](const double work){ return lent ? f::inside::lentAt(answer, 1, work) : f::inside::zeroAt(answer, answer.times, work); };
        c->lend.late.read(answer, lent, fixed >= 0 ? ms : std::max(0.0, learntMs - (empty || busyMs <= 0 ? 0 : std::max(0.0, at(busyMs) - at(0)))), decoded);
    }
    CallerEvents events;
    StorageSeen storage;
    int threads = 1;
    Ctx* c = nullptr;
    // (the time that went into what a read makes whichever way it goes, looks at the free memory and pinned buffers among them: not in what is learnt.
    // The GPU buffers of its parts are not in it: only a read that borrows nothing makes them, and gives them back as it ends, so they are its cost)
    double makingMs = 0;
    int making = 0;
    struct Making {
        Lending &l;
        const std::chrono::steady_clock::time_point from;
        explicit Making(Lending &x) : l(x), from(x.who && !x.making ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point()) { l.making++; }
        ~Making(){ if(!--l.making && l.who) l.makingMs += 1e3*std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count(); }
    };
    // (the looks at the free memory while a part's GPU buffers are made: they can take tens of ms while other programs start, whichever way it goes)
    struct Looks {
        Lending &l;
        const FreeCount &fc;
        const double before;
        Looks(Lending &x, const FreeCount &f) : l(x), fc(f), before(f.lookMs) {}
        ~Looks(){ if(l.who) l.makingMs += fc.lookMs - before; }
    };
    // (what became of the question. step: how far the read came towards one, in a few words; asked: whether the forecast decided about it, with
    // answer; empty: the caller's stream was seen empty; questionMs: what the question took, see askedAll; of a read that
    // borrows, up to the answer)
    const char* step = "not short";
    bool asked = false, empty = false, vain = false;
    cpptiff_forecast::Answer answer;
    std::vector<cpptiff_forecast::Answer> all;    // (the answers of every size asked about)
    cpptiff_forecast::Constants constants;
    cpptiff_forecast::Answer rest;     // (the answer of the last part asked for)
    cpptiff_forecast::Way went = cpptiff_forecast::AsWithZero;
    double questionMs = 0;
    // What asking costs a read: the time by which it ends later because it asked. The one value (cost) for all that goes by it: whether too little is to be won, the
    // pause after a question in vain, the account of what borrowing may cost, and what is not in the time taught. The asking took so many ms from askedAt on;
    // the GPU begins with the read once the program's work ends (workEnds) and the way it goes has done its part on the CPU. So a wait for that work that this
    // way has too costs nothing, nor do the strips' bytes read before a second question (readMs), which a loan keeps and a no does not.
    // The price of the second offer is another value and stays one: for how long the block is out from that question on, not what asking cost the read.
    // All on the clock of events.at
    double askedAt = 0, tookMs = 0, costMs = 0, ownMs = 0;
    bool got = false;                         // (it has a block)
    double readMs = 0, stoodMs = 0, stoodTo = -1;  // (stoodMs, stoodTo: how long it waited for that work before a second question, and until when)
    double askedMs = 0, askedOwnMs = 0;       // (what the askings before this one cost, of a read that asks for each part, and what of it the library did itself)
    double at(const std::chrono::steady_clock::time_point t) const { return 1e3*std::chrono::duration<double>(t - events.at).count(); }
    // (not known, as while it runs: as long as the forecast reckoned with, and no less than to the asking's end)
    double workEnds() const {
        if(empty) return 0;
        if(busyMs >= 0) return busyMs;
        const double known = events.busyMs();
        return known >= 0 ? known : stoodTo >= 0 ? stoodTo : std::max(askedAt + tookMs, answer.busyMs);
    }
    double cost() const {
        // (its part on the CPU. By the GPU: as the constants have it, since what such reads took more, or less, is the GPU's; the CPU's way: as they took,
        // and all of it where that is not known)
        const double host = got ? std::max(answer.hostLentMs, readMs) : !answer.zeroOnCpu ? answer.hostZeroMs : answer.hostZeroMs > 0 ? answer.times*answer.hostZeroMs : 1e9, ends = workEnds(), ready = askedAt + host;
        return std::max(0.0, std::max(ends, ready + tookMs - (got ? readMs : 0)) - std::max(ends, ready));
    }
    // Of it, at most, what the library did itself: without the lender's time and the wait for the program's work. Both are what the pause goes by
    double ownCost() const { return std::min(cost(), std::max(0.0, tookMs - (got ? readMs : 0) - (notOwn() - notOwnBefore))); }
    double notOwn() const { return who->askMs + who->backMs + stoodMs; }
    double notOwnBefore = 0;                  // (that of the askings before this one)
    int runs = 0, looks = 0, questions = 0, offers = 0;
    // (the parts of the read's own way as the forecast was told them, and those that ran)
    uint64_t ownTold = 0, ownRan = 0;
    bool toldCpu = false, ranCpu = false;     // (and whether by the CPU)
    // (set as the read's work is done: when, and how long the program's work went on. endMs: when the call was, its own GPU buffers or the block given back)
    double workMs = -1, busyMs = -1, endMs = -1;
    // (what each size was told to take, fewest parts first, and what had passed before the question: said by say)
    struct Told { uint64_t parts; double ms; } told[16] = {};
    int sizes = 0;
    double beforeMs = 0, learntMs = 0;
    // (of a read that asks for each part by itself: how many ran in a block, and why the rest did not, if so. It went neither way, but is told as a loan whose own time is not known: so the
    // account of what borrowing may cost has what it lost, if anything, and not its questions besides)
    int lentParts = 0;
    bool halfLent = false;
    std::string half;
    bool saidFits = false;                                                        // (with CPPTIFF_GPU_STRICT: its own way fits by the free memory, see LendKept::Pause's failed)
    bool asTold = false;                      // (it went the way that the forecast was asked about)
    std::unique_ptr<LenderThread<GpuTiffScratch, insideQuestion>> thread;
    // For tests (CPPTIFF_GPU_TEST_FAIL=heldlocks:0, said by say): the library's locks that the call holds as it calls the lender, tried from a thread of
    // its own. more: locks of the call alone
    std::string held;
    void lookAtLocks(const char* const when, const std::vector<std::mutex*> &more = {}){
        if(!c || !testHook("heldlocks", 0)) return;
        std::string h;
        std::thread([&]{
            h = heldLocks(*c);
            for(std::mutex* m : more){ if(m->try_lock()) m->unlock(); else h += " one of the call's own"; }
        }).join();
        held += std::string(" ")+when+": "+(h.empty() ? "none" : h)+";";
    }
    // What the read took goes into what the context has learnt. Returns why not, null where it did. failed: the read did, again: it failed in a block, or as it was given one, and then went as with 0
    const char* teach(const bool failed, const bool again){
        if(!asked) return failed || again ? "it failed" : "not asked";
        double waited = -1;
        bool disturbed = false;
        const char* why = failed ? "it failed" : learnt(waited, disturbed);
        const bool zero = went == cpptiff_forecast::AsWithZero;
        if(again && !failed){
            why = "it failed";
            disturbed = true;
        }
        // (a read that borrowed nothing is the comparison that was due, whether its time can be told or not: or none after it would borrow. Told, its time comes with tell; none only where
        // it failed. A read as with 0 is told with its wait for room on the GPU inside, however long it was: a read with borrowing off waits there too, so it is 0's own time, and one rare
        // long wait costs a few reads' time at most.)
        // (nor is one that failed in a block, or as it was given one, and then went so: what its first run lost is booked, and its second is told nowhere)
        if(zero && !again) cpptiff_forecast::compared(c->lend.zstd, all.data(), (int)all.size(), why ? waited : -1, disturbed);
        // (a loan that ended another way than told is told all the same, as one whose own time is not known: so the account of what borrowing may cost has it, and comparisons come)
        const bool otherLoan = !zero && !again && !failed && !asTold && !disturbed && StorageSeen::counted();
        // (one that waited, was the first, or the like: only that it was made, or comparisons would never come to a program whose loans always wait)
        if(why && !otherLoan){
            if(!zero && !again && !failed) cpptiff_forecast::waited(c->lend.zstd, answer, waited);
            return why;
        }
        cpptiff_forecast::tell(c->lend.zstd, constants, answer, went, waited, cpptiff_forecast::Busy(!asTold ? -1 : empty ? 0 : busyMs));
        return why;
    }
    // (why the read's time is not told, null where it is. waited: the time, above 0 for every read that ended well; disturbed: more is in it than the way takes)
    const char* learnt(double &waited, bool &disturbed){
        // (never in a read that ended well: readBody sets it before it ends)
        if(workMs < 0) return "another way than told";
        const double open = 1e-6*(double)storage.openNs.load()/std::max(1, threads);
        // (to the end of the call: one way gives back GPU buffers of its own there, the other the block)
        const double asking = went == cpptiff_forecast::AsWithZero ? askedMs + cost() : 0;
        waited = endMs - makingMs - open - asking;
        // (so that is what the read would have taken without asking, on the clock of the program's work. For one that is not told, more rather than less: with the opening of its files, whose
        // time is a mean over the threads, and whole where nothing would be left)
        const double left = waited;
        if(open > 0.25*waited) waited += open;
        if(!(waited > 0)) waited = endMs;
        const char* const other = !asTold && !halfLent ? "another way than told" : nullptr;
        if(other && went == cpptiff_forecast::AsWithZero) return other;
        disturbed = true;
        if(!storage.counts) return "the process's first read that asks";
        if(storage.waited()) return "it waited for its storage";
        // (never told apart here: another try would say no more)
        disturbed = StorageSeen::counted();
        if(!disturbed) return "waits are not counted here";
        learntMs = left;
        if(!(left > 0) || open > 0.25*left) return "opening its files took too long";
        disturbed = false;
        return other;
    }
    // For tests (CPPTIFF_GPU_TEST_FAIL=lendsays:0): a line of all this on stderr as the call ends, with a number made of what the context learnt (not of the time spent reading, which every read adds to, nor of how long reads waited)
    void say(const char* const taught, const char* const start) const {
        uint64_t h = 1469598103934665603ull;
        double pauses = 0, lost = 0, spent = 0;
        if(c){
            const auto add = [&](const uint64_t v){ h = (h ^ v)*1099511628211ull; };
            const cpptiff_forecast::State &s = c->lend.zstd;
            for(const auto &x : s.learnt) for(const auto &y : x) add(y.load());
            for(const auto &x : s.seen) add(x.load());
            for(const auto &x : s.untold) for(const auto &y : x) add(y.load());
            add(s.lostUs.load()); add(s.reads.load()); add(s.busy.load());
            for(const auto &x : c->lend.pauses) for(const auto &y : x) pauses = std::max(pauses, 1e-3*y.us.load());
            lost = 1e-3*(double)c->lend.zstd.lostUs.load();
            spent = 1e-3*(double)c->lend.zstd.spentUs.load();
        }
        // (every size's time, the shortest first)
        std::vector<Told> by(told, told + sizes);
        std::stable_sort(by.begin(), by.end(), [](const Told &x, const Told &y){ return x.ms < y.ms; });
        std::string all;
        char one[64];
        for(const Told &x : by){ std::snprintf(one, sizeof one, " %llu:%.3f", (unsigned long long)x.parts, x.ms); all += one; }
        std::fprintf(stderr, "cpp-tiff lending: %s%s | runs %d, looks %d, questions %d, offers %d | %s: %s, zero %.3f, lent %.3f, busy %.3f | took %.3f, buffers %.3f, open %.3f, question %.3f, busy %.3f%s | "
                     "%s | held:%s | reads %u, pause %.3f, lost %.3f, own parts %llu/%llu, by the %s/%s, state %016llx, before %.3f, end %.3f, learnt %.3f, stood %.3f, asking cost %.3f, its own work %.3f, booked%s, spent %.3f, late start %s, on trial %d, lent on trial %u, waited %u, account %.3f of %.3f, risk %.3f, parts and told:%s\n", half.c_str(), step, runs, looks, questions, offers, answer.way == cpptiff_forecast::Borrow ? "borrow" : "as with 0", answer.why, answer.zeroMs, answer.lentMs,
                     answer.busyMs, workMs, makingMs, 1e-6*(double)storage.openNs.load()/std::max(1, threads), questionMs, busyMs, empty ? " (empty)" : "", taught ? taught : "taught", held.c_str(),
                     c ? c->lend.zstd.reads.load() : 0, pauses, lost, (unsigned long long)ownTold, (unsigned long long)ownRan, toldCpu ? "CPU" : "GPU", ranCpu ? "CPU" : "GPU", (unsigned long long)h, beforeMs, endMs, learntMs, stoodMs, costMs, ownMs, booked.empty() ? " nothing" : booked.c_str(), spent, start ? start : "none", (int)(c && c->lend.onTrial.load()),
                     c ? c->lend.lent.load() : 0, c ? c->lend.waited.load() : 0, c ? c->lend.late.lostMs() : 0, c ? c->lend.late.spentMs() : 0, c && asked ? c->lend.late.risk(answer, constants) : 0, all.empty() ? " none" : all.c_str());
    }
};
}  // namespace
#endif
