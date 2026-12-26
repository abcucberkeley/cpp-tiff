// What a CUDA context keeps of its reads that may borrow GPU memory from their caller (GpuTiffScratch::Lender): how long reads took each way,
// what a question cost, the pauses after questions in vain, and a stream that times the program's own work. Internal to the library (not
// installed); all of it atomic, with no lock that an ended thread could leave held, and new with each context.
#ifndef CPPTIFF_LENDKEPT_H
#define CPPTIFF_LENDKEPT_H
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif
#define ZSTDWORK_NAMESPACE cpptiff_forecast
#define BORROWFORECAST_NAMESPACE cpptiff_forecast
#include "borrowforecast.h"
#include "pricedclock.h"
#include "lateaccount.h"

namespace ctcuda {

// Whether a read that asks waits to see the caller's stream empty. One that is may take as long as byMs to say so where another process is on the card (measured: 0.5 ms and less in 99 of 100). Behind
// longer work of the program's, as in a loop that queues a training step before each read, the wait is in vain and costs the read up to byMs: so not after as many reads in a row (enough) as measured
// such work. A stream that said so late ends the row, as its wait was worth it: with two reads a step the second would else be taken for busy, and get no loan, at every step. One taken for busy that
// was not, or nearly, ends it too, and if the wait had been skipped it takes twice as many from then on (at most most, never fewer again). An empty stream says nothing. Threads may lose a count
struct StreamLook {
    static constexpr double byMs = 1;
    static constexpr int most = 64;
    std::atomic<int> inRow{0}, enough{2};
    bool waits() const { return inRow.load() < enough.load(); }
    void late(){ inRow.store(0); }
    void behind(const double ms){
        const int n = inRow.load(), e = enough.load();
        if(ms > byMs){ if(n < most) inRow.store(n + 1); return; }
        if(n >= e && e < most) enough.store(2*e);
        inRow.store(0);
    }
};

struct LendKept {
    // (zstd's: the only strips whose time is forecast)
    cpptiff_forecast::State zstd;
    // (the clock in GHz to tell the card's times with, see pricedClock; 0: not asked yet)
    std::atomic<double> clock{0};
    // (the stream on which an event is recorded beside the one on the caller's stream, so that the two tell how long the program's work there
    // went on, see CallerEvents. Made by the first read that would ask and finds such work under way; never in a program whose stream is empty
    // at its reads. making: a read makes it now)
    std::atomic<void*> askStream{nullptr};
    std::atomic<bool> making{false};
    StreamLook look;
    // (what the last question took, from the look at the strips to the answer, in microseconds: no question where less can be won. Half a
    // millisecond until one was asked)
    std::atomic<uint32_t> questionUs{500};
    // (until when that holds: for 50 times what the question took, a minute at most. Then it counts as before any was asked, or a program whose questions took long for a
    // while, as from an allocator with many idle pieces, would not be asked for again once they are short: a read turned away for "little to win" times none)
    std::atomic<int64_t> questionHolds{0};
    void questionTook(const double ms){
        questionHolds.store(now() + (int64_t)(1e6*std::min((double)longestPauseMs, questionsPaused*ms)));
        questionUs.store((uint32_t)std::min(2.0*questionUs.load(), 1e3*ms) + 1);
    }
    double questionMs() const { const uint32_t us = questionUs.load(); return 1e-3*(us > 500 && now() >= questionHolds.load() ? 500 : us); }
    // (of the last question that a lender was asked, what its answer took, in microseconds: see where the offers are made)
    std::atomic<uint32_t> answerUs{0};
    // The pause after a question in vain: 50 times what it took, see pauseOf, and no less than twice the last one up to 5 s, until a read has borrowed. After the second answer in a
    // row that the program's other threads run (OthersRun) 50 times too, the same each time, so that such questions take 2 % of the time at most; not after the first,
    // since threads that rest at every other read would then be asked about hardly ever. By the allocator that is asked (Lender::kind) and the size of the read, in
    // powers of two. A loan ends the pauses of its own size, which then begin anew, and those
    // of all smaller ones, which go on doubling; those once: where the next question of that size is in vain too, only a loan of its own ends them. Else a small read
    // that nobody lends to would ask after each loan to a large one. A loan says nothing of a larger block.
    // As a pause ends one read asks, and the others go on without until it has its answer (mayAsk, settled), for as long again as the pause was at most
    enum { sizes = 48, longestPauseMs = 60000, longestDoubledMs = 5000, questionsPaused = 50 };
    // (failed: with CPPTIFF_GPU_STRICT a read of that size, which would have fitted by the free memory, was refused memory by the driver: the next one asks, whatever the
    // forecast or a pause says, or it might fail the same way for ever. Until one was served without lent memory: after a loan
    // the comparison would still be due, and fail again)
    struct Pause { std::atomic<int64_t> until{0}, lasted{0}, noted{0}; std::atomic<uint32_t> us{0}, othersRan{0}, above{0}; std::atomic<bool> failed{false}; };
    enum : uint32_t { EndedFromAbove = 1, InVainSince = 2 };
    Pause pauses[4][sizes];
    static int64_t now(){ return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static int sizeOf(const double decoded){ return decoded >= 1 ? std::min(std::ilogb(decoded), sizes - 1) : 0; }
    std::atomic<bool> &failed(const uint64_t kind, const double decoded){ return pauses[kind & 3][sizeOf(decoded)].failed; }
    bool paused(const uint64_t kind, const double decoded) const { return now() < pauses[kind & 3][sizeOf(decoded)].until.load(); }
    // nvCOMP's start for reads that could borrow only once it has started (startToLend): what it may cost; onTrial: it was made so, and no read since would have
    // made it with CPPTIFF_GPU_LEND=0 (see Ctx::startMark); trying: a read is at it now; wasFree: the GPU was free as the last read that looked ended, and since
    // then nothing but the account kept a read from looking; waited: the loans that waited for the account since; lent: those that were given
    LateAccount late;
    std::atomic<bool> onTrial{false}, trying{false}, wasFree{false};
    std::atomic<uint32_t> waited{0}, lent{0};
    // Whether a read of that size may ask now. mine: not 0 where a pause has just ended and this is the read that asks: settled takes it once the answer is there
    bool mayAsk(const uint64_t kind, const double decoded, int64_t &mine){
        Pause &p = pauses[kind & 3][sizeOf(decoded)];
        int64_t until = p.until.load();
        mine = 0;
        if(!until) return true;
        const int64_t t = now();
        if(t < until) return false;
        const int64_t held = t + std::max<int64_t>(p.lasted.load(), 1);
        if(!p.until.compare_exchange_strong(until, held)) return false;
        mine = held;
        return true;
    }
    // (before the answer is booked, and where the read did not ask after all: the next read may)
    void settled(const uint64_t kind, const double decoded, int64_t &mine){
        if(mine) pauses[kind & 3][sizeOf(decoded)].until.compare_exchange_strong(mine, now());
        mine = 0;
    }
    // (whether it was for the program's other threads that the last question of that size was answered with nothing)
    bool forOthers(const uint64_t kind, const double decoded) const { return pauses[kind & 3][sizeOf(decoded)].othersRan.load() > 0; }
    // (ownMs: what was in vain of the read's own work, 50 times that and a minute at most; costMs: all by which the read ends later, the lender's time too, 50 times
    // that and 5 s at most. Nothing for a question by which the read ends no later, since the program's own work on the GPU goes on for longer: the next read asks again, and
    // delays no read by it either. Each such question holds Python's lock for less than that work goes on, once a read; no pause bounds how often)
    static double pauseOf(const double ownMs, const double costMs){ return std::max(std::min((double)longestPauseMs, questionsPaused*ownMs), std::min((double)longestDoubledMs, questionsPaused*costMs)); }
    // (began: when the question did. One that began before the last one in vain was noted counts as the same: it doubles nothing, and only makes the pause longer where
    // what it took itself asks for that)
    void inVain(const uint64_t kind, const double decoded, const double ownMs, const double costMs, const int64_t began){
        Pause &p = pauses[kind & 3][sizeOf(decoded)];
        const int64_t t = now();
        int64_t last = p.noted.load();
        const bool same = began < last || !p.noted.compare_exchange_strong(last, t);
        const double ms = std::max(same ? 0 : std::min((double)longestDoubledMs, 2e-3*p.us.load()), pauseOf(ownMs, costMs));
        if(same && t + (int64_t)(1e6*ms) <= p.until.load()) return;
        uint32_t above = EndedFromAbove;
        p.above.compare_exchange_strong(above, InVainSince);
        p.othersRan.store(0);
        p.us.store((uint32_t)(1e3*ms));
        p.lasted.store((int64_t)(1e6*ms));
        p.until.store(t + (int64_t)(1e6*ms));
    }
    void othersRun(const uint64_t kind, const double decoded, const double ownMs, const double costMs){
        Pause &p = pauses[kind & 3][sizeOf(decoded)];
        if(p.othersRan.fetch_add(1) == 0) return;
        const int64_t t = now(), lasts = (int64_t)(1e6*pauseOf(ownMs, costMs));
        if(t + lasts <= p.until.load()) return;
        p.lasted.store(lasts);
        p.until.store(t + lasts);
    }
    // (Unread: a piece would serve)
    void otherAnswer(const uint64_t kind, const double decoded){ pauses[kind & 3][sizeOf(decoded)].othersRan.store(0); }
    void borrowed(const uint64_t kind, const double decoded){
        for(int i = 0; i <= sizeOf(decoded); i++){
            Pause &p = pauses[kind & 3][i];
            p.othersRan.store(0);
            if(i == sizeOf(decoded)){
                p.us.store(0);
                p.above.store(0);
            }
            else if(p.above.load() == InVainSince) continue;
            else if(p.us.load()) p.above.store(EndedFromAbove);
            p.until.store(0);
        }
    }
};

}  // namespace ctcuda
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif
#endif
