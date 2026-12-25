// What starting nvCOMP only so that later reads can borrow may cost: the account of a CUDA context. Internal to the library (not installed); no driver in it.
//
// A program whose short zstd reads all go by the CPU never starts nvCOMP, and a read borrows only where nvCOMP has started. So the library may start it as such a read ends
// (startForLending), and the loans after that are on trial for as long as the program itself would not have started it. All that this takes beyond the way of 0 stays
// within a share of the time spent in such reads so far, with nothing allowed beforehand: a program of a few reads pays nothing. Nor does it pay for the question: until the time
// spent could allow a start, a read asks nothing, and only its time is noted (tooEarly, early).
#ifndef CPPTIFF_LATEACCOUNT_H
#define CPPTIFF_LATEACCOUNT_H
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include "borrowforecast.h"

namespace ctcuda {

class LateAccount {
public:
    // (ms: what a start is reckoned at beforehand; booked is what it took. And the share of the time in short reads that all of it may take)
    static constexpr double startMs = 30, startShare = 0.02;
    // By how much a loan to this read may take longer than its way by the CPU, by the read's own answer: the forecast's error for a loan never measured, or for one like the last
    double risk(const cpptiff_forecast::Answer &a, const cpptiff_forecast::Constants &k) const {
        std::lock_guard<std::mutex> g(m);
        const double u = lentSort < 0 ? (k.unsureOnce >= 0 && zeros >= 2 && a.sort == zeroSort && a.sameZero == zeroKey ? k.unsureOnce : k.unsure)
                                      : a.sort != lentSort ? k.lentOther : a.sameLent == lentKey ? k.lentSame : k.lentSort;
        return std::max(0.0, a.lentMs*std::exp(u) - a.zeroMs);
    }
    bool mayStart(const double risk) const { return holds(startMs + risk); }
    bool mayLend(const double risk) const { return holds(risk); }
    // Whether a read of so many bytes comes too early to ask: more than earlyReads such reads before the time spent could allow a start. So many ask before it, for the forecast: the
    // first may teach it nothing, it can take three to be sure, and a start needs two in a row that say so. Once a read was not too early, none is
    bool tooEarly(const double bytes){
        std::lock_guard<std::mutex> g(m);
        return !open && !(open = msPerByte*(earlyBytes + earlyReads*bytes) >= startMs/startShare);
    }
    // One that asked nothing for that took ms
    void early(const double bytes, const double ms){
        std::lock_guard<std::mutex> g(m);
        earlyBytes += bytes;
        fastest(bytes, ms);
    }
    // A short zstd read that took ms, as the forecast was told it: lent or not
    void read(const cpptiff_forecast::Answer &a, const bool lent, const double ms, const double bytes = 0){
        std::lock_guard<std::mutex> g(m);
        spent += ms;
        if(lent) return;
        fastest(bytes, ms);
        if(a.sort != zeroSort || a.sameZero != zeroKey) zeros = 0;
        zeroSort = a.sort;
        zeroKey = a.sameZero;
        zeros++;
    }
    // A loan after such a start, of a read that took ms
    void loan(const cpptiff_forecast::Answer &a, const double ms){
        std::lock_guard<std::mutex> g(m);
        lost += std::max(0.0, ms - a.zeroMs);
        lentSort = a.sort;
        lentKey = a.sameLent;
    }
    // A start, or a try that came to none
    void tried(const double ms){
        std::lock_guard<std::mutex> g(m);
        lost += std::max(0.0, ms);
    }
    double spentMs() const { std::lock_guard<std::mutex> g(m); return spent + msPerByte*earlyBytes; }
    double lostMs() const { std::lock_guard<std::mutex> g(m); return lost; }
private:
    bool holds(const double more) const {
        std::lock_guard<std::mutex> g(m);
        // (the early ones too, but not before a read was told: where none can be, nothing is started)
        return lost + more <= startShare*(spent > 0 ? spent + msPerByte*earlyBytes : 0);
    }
    // (nobody looked whether an early read waited for its storage or the program's work: so they count with their bytes, at the least time a byte that any read not lent to took)
    void fastest(const double bytes, const double ms){ if(bytes > 0 && ms > 0) msPerByte = msPerByte > 0 ? std::min(msPerByte, ms/bytes) : ms/bytes; }
    static constexpr double earlyReads = 5;
    mutable std::mutex m;
    double spent = 0, lost = 0, earlyBytes = 0, msPerByte = 0;
    bool open = false;
    int lentSort = -1, zeroSort = -1, zeros = 0;
    uint32_t lentKey = 0, zeroKey = 0;
};

}  // namespace ctcuda
#endif
