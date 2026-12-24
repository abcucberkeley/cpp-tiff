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

namespace ctcuda {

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
    // (what the last question took, from the look at the strips to the answer, in microseconds: no question where less can be won. Half a
    // millisecond until one was asked)
    std::atomic<uint32_t> questionUs{500};
    // The pause after a question in vain, twice as long each time until a read has borrowed: by the allocator that is asked (Lender::kind) and
    // the size of the read
    enum { firstPauseMs = 10, longestPauseMs = 10000 };
    struct Pause { std::atomic<int64_t> until{0}; std::atomic<uint32_t> ms{0}; };
    Pause pauses[4][4];
    static int64_t now(){ return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static int sizeOf(const double decoded){ return decoded <= 25e6 ? 0 : decoded <= 100e6 ? 1 : decoded <= 400e6 ? 2 : 3; }
    bool paused(const uint64_t kind, const double decoded) const { return now() < pauses[kind & 3][sizeOf(decoded)].until.load(); }
    void inVain(const uint64_t kind, const double decoded){
        Pause &p = pauses[kind & 3][sizeOf(decoded)];
        const uint32_t was = p.ms.load(), ms = !was ? (uint32_t)firstPauseMs : was >= longestPauseMs/2 ? (uint32_t)longestPauseMs : 2*was;
        p.ms.store(ms);
        p.until.store(now() + (int64_t)ms*1000000);
    }
    void borrowed(const uint64_t kind){ for(Pause &p : pauses[kind & 3]){ p.ms.store(0); p.until.store(0); } }
};

}  // namespace ctcuda
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif
#endif
