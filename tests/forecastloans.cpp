// borrowforecast.h, what check_answers.cpp has not: the reviews' rows, loans that waited (waited), the packed words against plain numbers, the borders of the sizes. Each line printed is a miss
#define BORROWFORECAST_NAMESPACE bf
#include "borrowforecast.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <string>
#include <vector>
static int bad = 0, done = 0;
#define CHECK(x) do{ done++; if(!(x)){ if(bad++ < 40) std::printf("line %d: %s\n", __LINE__, #x); } }while(0)
static const bf::Constants c = bf::constantsFor(8, 1.41, false);
static bf::Batch b;
static bf::Answer asks(const bf::State &s, const bool cpu, const double lent, const double zero, const int content = 3, const double before = 0, const double busy = 0){
    b.decoded = 64e6; b.stored = 32e6; b.frames = 64;
    bf::Question p; p.own.batches = &b; p.own.count = 1; p.lent = p.own; p.zeroOnCpu = cpu; p.cpus = 8; p.before = before; p.busyMs = busy;
    p.given.zeroMs = zero; p.given.zeroHostMs = 1; p.given.lentMs = lent; p.given.lentHostMs = 1; p.given.content = content; p.given.measured = true; return bf::ask(s, c, p); }
static int untilDue(bf::State &s, const bool cpu, const double lent = 10, const double zero = 100){ int n = 0; for(; n < 500; n++){ const bf::Answer x = asks(s, cpu, lent, zero); if(x.due) break; if(x.way != bf::Borrow) return -1; bf::tell(s, c, x, bf::Borrow, lent); } return n; }
static bool near(const double a, const double b, const double by = 0.5){ return std::fabs(a - b) < by; }
// a program's reads, "w" lent and "c" as with 0, as runs: "4w 9c "
static std::string runs(const std::string &h){ std::string o; for(size_t i = 0; i < h.size();){ size_t j = i; while(j < h.size() && h[j] == h[i]) j++; o += std::to_string(j - i) + h[i] + " "; i = j; } return o; }

// what the review of version 10 found unchecked
static void rows(){ for(const bool cpu : {false, true}){
    // the price: half of what is left beside what was told; beside work
    { bf::State s; bf::tell(s, c, asks(s, cpu, 60, 100, 3, 40), bf::AsWithZero, 140); bf::tell(s, c, asks(s, cpu, 60, 100, 3, 40), bf::Borrow, 144); bf::Answer x; for(int i = 0; i < 30; i++){ x = asks(s, cpu, 60, 100, 3, 40); if(x.second) break; bf::tell(s, c, x, bf::AsWithZero, 140); } CHECK(x.second && near(x.zeroMs, 140) && near(x.offerMs, 90)); }
    { bf::State s; bf::tell(s, c, asks(s, cpu, 30, 100), bf::AsWithZero, 100); bf::tell(s, c, asks(s, cpu, 30, 100), bf::Borrow, 103); bf::Answer x; for(int i = 0; i < 30; i++){ x = asks(s, cpu, 30, 100); if(x.second) break; bf::tell(s, c, x, bf::AsWithZero, 100); } x = asks(s, cpu, 30, 100, 3, 0, 20); CHECK(x.second && near(x.offerMs, 49, 1.1)); }
    // (a second try told a little faster: the constants' price, not held at half)
    if(cpu){ bf::State s; bf::tell(s, c, asks(s, cpu, 20, 100, 9), bf::AsWithZero, 100); bf::tell(s, c, asks(s, cpu, 20, 100, 9), bf::Borrow, 27); bf::Answer x; for(int i = 0; i < 30; i++){ x = asks(s, cpu, 70, 100); if(x.second) break; bf::tell(s, c, x, bf::AsWithZero, 100); } CHECK(x.second && x.lentMs < 0.97*x.zeroMs && near(x.offerMs, 70, 0.5)); }
    // a second try among the answers, not the first of them
    { bf::State s; bf::tell(s, c, asks(s, cpu, 60, 100), bf::AsWithZero, 100); bf::tell(s, c, asks(s, cpu, 60, 100), bf::Borrow, 103); int tries = 0; for(int i = 0; i < 90; i++){ bf::Answer x[2] = {asks(s, cpu, 130, 100), asks(s, cpu, 60, 100)}; CHECK(!x[0].second); tries += x[1].second; bf::compared(s, x, 2, -1, false); bf::tell(s, c, x[1], bf::AsWithZero, 100); } CHECK(tries == 5); }
    // it leaves the rest of what is known of the block alone, also after 256 loans
    { bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); for(int i = 0; i < 300; i++){ const bf::Answer x = asks(s, cpu, 10, 100); bf::tell(s, c, x, x.due ? bf::AsWithZero : bf::Borrow, x.due ? 100 : 10); } bf::Answer x = asks(s, cpu, 10, 100); const uint64_t was = s.learnt[x.sort][2].load(); x.second = true; x.due = false; bf::compared(s, &x, 1, -1, false); CHECK((s.learnt[x.sort][2].load() & 0xFFFFFFFFFFFFULL) == (was & 0xFFFFFFFFFFFFULL)); }
    // fixed times, for tests: in place of a time, never of none
    { bf::State s; untilDue(s, cpu); s.fixTimes(40, 10); bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 5000, false); x = asks(s, cpu, 10, 100); CHECK(!x.due && near(x.zeroMs, 40)); }
    { bf::State s; untilDue(s, cpu); s.fixTimes(40, 10); bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, -1, false); x = asks(s, cpu, 10, 100); CHECK(x.due && near(x.zeroMs, 100, 1)); }
    // what was told is not the way's own
    { bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); untilDue(s, cpu); bf::Answer x = asks(s, cpu, 10, 100, 3, 50); CHECK(x.due); bf::compared(s, &x, 1, 90, false); CHECK(near(asks(s, cpu, 10, 100).zeroMs, 40)); }
    // a time that only compared was given: one measure, no more
    { bf::State s; untilDue(s, cpu); const bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 60, false); CHECK(untilDue(s, cpu) == 12); }
    // made again: all that was due stays due (0 and the block known)
    { bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); untilDue(s, cpu); int n = 0; for(; n < 100; n++){ const bf::Answer x = asks(s, cpu, 10, 100); if(!x.due) break; bf::compared(s, &x, 1, 150, true); } CHECK(n == 9); }
    // a size that was not due keeps its count
    { bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); untilDue(s, cpu); bf::Answer x[2] = {asks(s, cpu, 10, 100), asks(s, cpu, 20, 100)}; bf::tell(s, c, x[1], bf::Borrow, 20); x[1].due = false; bf::compared(s, x, 2, 300, false); bf::inside::Seen l; const int at = bf::inside::find(s, x[1].sort, 2, x[1].sameLent, l); CHECK(at >= 0 && l.since == 1); }
    // its time goes to the others of the sort too, measured before or not
    for(const bool measured : {false, true}){ bf::State s; if(measured) bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); untilDue(s, cpu); const bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 40, false); const bf::Answer o = asks(s, cpu, 20, 200); CHECK(o.sort == x.sort && near(o.zeroMs, 80, 1) && o.lowZeroMs < 70); }
    // failed ones: for good, however many
    { bf::State s; untilDue(s, cpu); for(int i = 0; i < 200; i++){ const bf::Answer x = asks(s, cpu, 10, 100); CHECK(x.due); bf::compared(s, &x, 1, -1, false); } }
    // failed ones among disturbed ones: the row still ends
    { bf::State s; untilDue(s, cpu); int n = 0; for(; n < 400; n++){ const bf::Answer x = asks(s, cpu, 10, 100); if(!x.due) break; bf::compared(s, &x, 1, n % 10 == 9 ? -1 : 150, true); } CHECK(n < 40); }
    // spent: as much as 0 is believed to take, not as the constants tell it
    { bf::State s; for(int i = 0; i < 6; i++) bf::tell(s, c, asks(s, cpu, 99, 100), bf::AsWithZero, 40); const bf::Answer x = asks(s, cpu, 99, 100); const uint64_t was = s.spentUs.load(); CHECK(!x.due && near(x.zeroMs, 40)); bf::compared(s, &x, 1, 90, true); CHECK(near((s.spentUs.load() - was)/1e3, 40)); }
    // the one not seen for longest goes: one that was compared counts as seen
    { bf::State s; const double z[] = {50, 70, 100, 140}; for(const double v : z) bf::tell(s, c, asks(s, cpu, 0.1*v, v), bf::AsWithZero, 0.5*v); for(int i = 0; i < 9; i++) bf::tell(s, c, asks(s, cpu, 7, 70), bf::Borrow, 7); bf::Answer x = asks(s, cpu, 5, 50); x.due = true; bf::compared(s, &x, 1, 300, false); bf::tell(s, c, asks(s, cpu, 20, 200), bf::AsWithZero, 100); bf::inside::Seen l; CHECK(bf::inside::find(s, x.sort, cpu ? 0 : 1, x.sameZero, l) >= 0); }
} }

// two more, of what the lender is told and of a content beside one that is compared every few reads
static void more(){
    // (a first try, the block told as slow as 0, whose reads took three times their forecast: it may be as far below its own as 0 was above, 9/3 ms, less than half of 0)
    { bf::State s; bf::tell(s, c, asks(s, false, 10, 100, 5), bf::AsWithZero, 100); bf::tell(s, c, asks(s, false, 10, 100, 5), bf::Borrow, 10); for(int i = 0; i < 5; i++){ const bf::Answer x = asks(s, false, 9, 3); if(!x.way) bf::compared(s, &x, 1, -1, false); bf::tell(s, c, x, bf::AsWithZero, 9); }
      const bf::Answer x = asks(s, false, 9, 3); CHECK(x.way && !x.second && near(x.zeroMs, 9, 0.1) && near(x.lentMs, 9, 0.1) && near(x.offerMs, 3, 0.1)); }
    // (the comparisons of the other cannot be told, and end the sort's count: after 32 borrowed reads of its own at most, also where none of the last five was told)
    { bf::State s; int n = 0, most = 0, compared = 0; for(int i = 0; i < 1500; i++){ const bf::Answer y = asks(s, false, 94, 100); if(y.way) bf::tell(s, c, y, bf::Borrow, 94); else bf::compared(s, &y, 1, 200, false); for(int j = 0; j < 2; j++){ const bf::Answer x = asks(s, false, 10, 100); CHECK(x.sort == y.sort); if(x.way){ bf::tell(s, c, x, bf::Borrow, 10); most = ++n > most ? n : most; } else{ bf::compared(s, &x, 1, 150, false); n = 0; compared++; } } } CHECK(most == 32 && compared > 80); }
    // (an answer of a read that has no way through the block has 0's time all the same: nothing of it is counted)
    for(const bool cpu : {false, true}){ bf::State s; bf::Batch p; p.decoded = 64e6; p.stored = 32e6; p.frames = 64; bf::Question q; q.own.batches = &p; q.own.count = 1; q.zeroOnCpu = cpu; q.given.zeroMs = 100; q.given.zeroHostMs = 1; q.given.lentMs = 10; q.given.lentHostMs = 1; q.given.measured = true; if(cpu) q.lent = q.own, q.lent.batches = nullptr;
      const bf::Answer x = bf::ask(s, c, q); CHECK(!x.way && !x.learns); bf::compared(s, &x, 1, 150, true); bf::waited(s, x, 50); CHECK(!s.spentUs.load() && !s.reads.load()); for(const auto &w : s.waits) CHECK(!w[0].load() && !w[1].load()); bf::Answer y = x; y.zeroMs = 100; bf::compared(s, &y, 1, 150, false); CHECK(!s.spentUs.load()); }
    // (a second try is said only with a loan: not where the comparison due before it comes first)
    for(const bool cpu : {false, true}){ bf::State s; bf::tell(s, c, asks(s, cpu, 60, 100), bf::AsWithZero, 100); bf::tell(s, c, asks(s, cpu, 60, 100), bf::Borrow, 110); int both = 0; for(int i = 0; i < 60; i++){ const bf::Answer x = asks(s, cpu, 60, 100); CHECK(!x.second || x.way); if(x.second){ bf::Answer y = asks(s, cpu, 10, 100); y.due = true; bf::compared(s, &y, 1, -1, false); const bf::Answer z = asks(s, cpu, 60, 100); CHECK(!z.way && z.due && !z.second); both++; break; } bf::compared(s, &x, 1, -1, false); bf::tell(s, c, x, bf::AsWithZero, 100); } CHECK(both == 1); }
}

// how soon a content is lent again whose loans were dear for a while: only its first dear loan and each dear second try put the next one off, not every dear loan of a content that had gained much
static void tries(){ for(const bool cpu : {false, true}){
    const auto told = [&](bf::State &s, const bf::Answer &x, const double lent){ if(x.way == bf::Borrow) bf::tell(s, c, x, bf::Borrow, lent); else{ bf::compared(s, &x, 1, -1, false); bf::tell(s, c, x, bf::AsWithZero, 100); } return x.way == bf::Borrow; };
    // (0 takes 100, a loan 50 or 20, then 130 for a while, then as before: the next loan)
    const auto next = [&](const double good, const int dear){ bf::State s; int loans = 0, n = 0; for(int i = 0; i < 60; i++) told(s, asks(s, cpu, good, 100), good); for(int i = 0; i < dear; i++) loans += told(s, asks(s, cpu, good, 100), 130); CHECK(loans >= 3); for(; n < 20000; n++) if(told(s, asks(s, cpu, good, 100), good)) break; return n; };
    CHECK(next(50, 100) <= 32); CHECK(next(50, 30) <= 16); CHECK(next(20, 300) <= 64); CHECK(next(20, 1000) <= 512);
    // (dear from its first loan on: again after 16 reads of its sort, then after 32, 64 ... 8192, and no later than that)
    { bf::State s; bf::tell(s, c, asks(s, cpu, 60, 100), bf::AsWithZero, 100); CHECK(told(s, asks(s, cpu, 60, 100), 103)); int gap = 0; std::string h; for(int i = 0; i < 40000; i++){ const bf::Answer x = asks(s, cpu, 60, 100); CHECK(x.second == (x.way == bf::Borrow)); if(told(s, x, 103)){ h += std::to_string(gap) + " "; gap = 0; } else gap++; }
      CHECK(h == "16 32 64 128 256 512 1024 2048 4096 8192 8192 8192 "); if(h != "16 32 64 128 256 512 1024 2048 4096 8192 8192 8192 ") std::printf("  %s\n", h.c_str()); }
    // (a loan that was worth it ends the row: dear again, and told so after eight more, the next one comes after 16 reads, not after 128)
    { bf::State s; bf::tell(s, c, asks(s, cpu, 60, 100), bf::AsWithZero, 100); int loans = 0, gap = 0; std::string h; for(int i = 0; i < 4000 && loans < 14; i++){ const bf::Answer x = asks(s, cpu, 60, 100); if(told(s, x, loans == 4 ? 60 : 103)){ loans++; h += std::to_string(gap) + " "; gap = 0; } else gap++; } CHECK(h == "0 16 32 64 128 0 0 0 0 0 0 1 0 16 "); if(h != "0 16 32 64 128 0 0 0 0 0 0 1 0 16 ") std::printf("  %s\n", h.c_str()); }
    // (eight asked before any is told, all dear: one try, not eight. Eight second tries at once are eight. More of them, or dearer ones, wait for the budget: what they lost)
    { bf::State s; bf::tell(s, c, asks(s, cpu, 60, 100), bf::AsWithZero, 100); bf::Answer x[8]; for(bf::Answer &a : x){ a = asks(s, cpu, 60, 100); CHECK(a.way == bf::Borrow && !a.second); } for(const bf::Answer &a : x) told(s, a, 100.3); int gap = 0; for(; gap < 20000; gap++){ const bf::Answer a = asks(s, cpu, 60, 100); if(a.way == bf::Borrow) break; told(s, a, 100.3); } CHECK(gap == 16);
      for(bf::Answer &a : x){ a = asks(s, cpu, 60, 100); CHECK(a.second); } for(const bf::Answer &a : x) told(s, a, 100.3); for(gap = 0; gap < 20000; gap++){ const bf::Answer a = asks(s, cpu, 60, 100); if(a.way == bf::Borrow) break; told(s, a, 100.3); } CHECK(gap == 4096); }
} }

// the class of a read's size, cut in n parts, evenly or not, against whole numbers
static void sizes(){
    static bf::State s; const auto cls = [](const uint64_t v){ return v <= 25000000 ? 0 : v <= 100000000 ? 1 : v <= 400000000 ? 2 : 3; };
    for(const uint64_t edge : {25000000ull, 100000000ull, 400000000ull}) for(int d = -2; d <= 2; d++){ const uint64_t all = edge + d; for(int n = 1; n <= 20000; n += n < 3000 ? 1 : 97) for(int form = 0; form < 3; form++){ bf::Batch b[3]; int k = 1; 
        if(form == 0){ b[0].times = n; b[0].decoded = (double)all/n; b[0].frames = 100./n; b[0].stored = 0.5*all/n; }
        else if(form == 1){ if(n < 2) continue; const uint64_t part = all/n; k = 2; b[0].times = n - 1; b[0].decoded = part; b[1].times = 1; b[1].decoded = all - part*(n - 1); for(int j = 0; j < 2; j++){ b[j].frames = 100./n; b[j].stored = 0.5*b[j].decoded; } }
        else{ const double sh = all/3.; k = 3; for(int j = 0; j < 3; j++){ b[j].times = n; b[j].decoded = sh/n; b[j].frames = 100./3/n; b[j].stored = 0.5*sh/n; } }
        bf::Question q; q.own.batches = b; q.own.count = k; q.lent = q.own; q.cpus = 8; q.given.zeroMs = 100; q.given.zeroHostMs = 1; q.given.lentMs = 30; q.given.content = 3; q.given.measured = true; CHECK((bf::ask(s, c, q).sort & 3) == cls(all)); } }
    // (in 3 to 40 parts of any share, whose sum is off by more than one step of a double now and then)
    std::mt19937 g(3); int off = 0;
    for(const uint64_t edge : {25000000ull, 100000000ull, 400000000ull}) for(int i = 0; i < 3000; i++) for(const int d : {0, 1}){ const double all = (double)(edge + d); bf::Batch b[40]; const int n = 3 + (int)(g() % 38); double shares = 0, sum = 0; for(int j = 0; j < n; j++) shares += b[j].frames = 1 + g() % 1000; for(int j = 0; j < n; j++){ b[j].times = 1; b[j].decoded = all*b[j].frames/shares; b[j].stored = 0.5*b[j].decoded; sum += b[j].decoded; } off += sum > all*(1 + 3e-16);
        bf::Question q; q.own.batches = b; q.own.count = n; q.lent = q.own; q.cpus = 8; q.given.zeroMs = 100; q.given.zeroHostMs = 1; q.given.lentMs = 30; q.given.content = 3; q.given.measured = true; CHECK((bf::ask(s, c, q).sort & 3) == cls(edge + d)); }
    CHECK(off > 100);
}

// loans whose time is not their own
static void loans(){ const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity(); for(const bool cpu : {false, true}){
    // (they count as borrowed, whatever was told before and whether they have a time or none: the next comparison after 4, 8, 16, 32, 32 ... of them, as after told ones)
    for(const int told : {0, 1, 5, 40}) for(const double ms : {60., 0., -1., nan, inf}){ bf::State s; std::string h; int n = 0; for(int i = 0; i < 400; i++){ const bf::Answer x = asks(s, cpu, 10, 100); if(!x.way){ h += 'c'; CHECK(x.due); bf::compared(s, &x, 1, 150, true); } else{ h += 'w'; if(n++ < told) bf::tell(s, c, x, bf::Borrow, 10); else bf::waited(s, x, ms); } }
        CHECK(runs(h) == "4w 9c 8w 2c 16w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 30w "); }
    // (the same where the reads as with 0 are told: one comparison each time)
    for(const int told : {0, 1, 5}) for(const double ms : {60., 0., -1.}){ bf::State s; std::string h; int n = 0; for(int i = 0; i < 400; i++){ const bf::Answer x = asks(s, cpu, 10, 100); if(!x.way){ h += 'c'; bf::compared(s, &x, 1, -1, false); bf::tell(s, c, x, bf::AsWithZero, 100); } else{ h += 'w'; if(n++ < told) bf::tell(s, c, x, bf::Borrow, 10); else bf::waited(s, x, ms); } }
        CHECK(runs(h) == "4w 1c 6w 1c 16w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 32w 1c 8w "); }
    // (0 measured first: 6, 12, 24, 32)
    { bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); std::string h; for(int i = 0; i < 120; i++){ const bf::Answer x = asks(s, cpu, 10, 100); h += x.way ? 'w' : 'c'; if(x.way) bf::waited(s, x, 60); else bf::compared(s, &x, 1, 150, true); } CHECK(runs(h) == "6w 9c 12w 2c 24w 1c 32w 1c 32w 1c "); }
    // (beside a content that is told and compared: its comparisons do not stand for this one's, whose block was never measured)
    { bf::State s; int n = 0, most = 0, compared = 0; for(int i = 0; i < 1000; i++){ const bf::Answer y = asks(s, cpu, 20, 200); if(!y.way) bf::compared(s, &y, 1, -1, false); bf::tell(s, c, y, y.way, y.way ? 20 : 200); const bf::Answer x = asks(s, cpu, 10, 100); CHECK(x.sort == y.sort && x.sameLent != y.sameLent && x.sameZero != y.sameZero); if(x.way){ bf::waited(s, x, 60); most = ++n > most ? n : most; } else{ CHECK(x.due); compared++; n = 0; bf::compared(s, &x, 1, 150, true); } } CHECK(most <= 32 && compared > 25 && compared < 200); }
    // (nor do its sort's, where another content of it is told as with 0 at every read: then it is compared by its own count)
    { bf::State s; std::string h; for(int i = 0; i < 400; i++){ const bf::Answer v = asks(s, cpu, 300, 150); CHECK(!v.way && !v.due); bf::compared(s, &v, 1, -1, false); bf::tell(s, c, v, bf::AsWithZero, 150); const bf::Answer x = asks(s, cpu, 10, 100); CHECK(x.sort == v.sort); h += x.way ? 'w' : x.due ? 'c' : '?'; if(x.way) bf::waited(s, x, 60); else bf::compared(s, &x, 1, 150, true); } CHECK(!runs(h).compare(0, 27, "8w 9c 8w 3c 8w 3c 8w 3c 8w ")); }
    // (its block, never measured, is taken to be what its sort shows, as before)
    { bf::State s; for(int i = 0; i < 6; i++){ const bf::Answer y = asks(s, cpu, 20, 200); if(!y.way) bf::compared(s, &y, 1, -1, false); bf::tell(s, c, y, y.way, y.way ? 30 : 200); } const bf::Answer x = asks(s, cpu, 10, 100); CHECK(x.way && near(x.lentMs, 15, 0.1)); bf::waited(s, x, 60); const bf::Answer y = asks(s, cpu, 10, 100); CHECK(y.way && y.lentMs == x.lentMs && y.zeroMs == x.zeroMs); }
    // (no measured time moves, and nothing in the account; the block of this content is as little known as before)
    for(const bool told : {false, true}){ bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); if(told) bf::tell(s, c, asks(s, cpu, 10, 100), bf::Borrow, 12); const bf::Answer x = asks(s, cpu, 10, 100); const uint64_t spent = s.spentUs.load(), lost = s.lostUs.load(); const unsigned reads = s.reads.load(); const bf::inside::Learnt z = bf::inside::load(s, x.sort, cpu ? 0 : 1), l = bf::inside::load(s, x.sort, 2);
        for(const double ms : {500., 11., 1.}) bf::waited(s, x, ms);
        const bf::Answer y = asks(s, cpu, 10, 100); const bf::inside::Learnt z1 = bf::inside::load(s, x.sort, cpu ? 0 : 1), l1 = bf::inside::load(s, x.sort, 2);
        CHECK(x.way && y.way && y.zeroMs == x.zeroMs && y.lentMs == x.lentMs && y.lowZeroMs == x.lowZeroMs && y.offerMs == x.offerMs && s.spentUs.load() == spent && s.lostUs.load() == lost && s.reads.load() == reads + 3);
        CHECK(z1.off == z.off && z1.least == z.least && z1.n == z.n && z1.count == z.count && l1.off == l.off && l1.least == l.least && l1.n == l.n && l1.bad == l.bad && l1.count == l.count + 3);
        // (the first of its loans that is told is its first measure, whole; the count of those since the last comparison stays)
        bf::tell(s, c, y, bf::Borrow, 20); bf::inside::Seen e; CHECK(bf::inside::find(s, x.sort, 2, x.sameLent, e) >= 0 && e.since == (told ? 5 : 4) && e.n == (told ? 2 : 1) && e.apart > -1); CHECK(near(asks(s, cpu, 10, 100).lentMs, told ? 16 : 20, 1)); }
    // (one hidden by the program's work, before any was measured, leaves the block as unknown)
    { bf::State s; const bf::Answer x = asks(s, cpu, 10, 100); bf::waited(s, x, 60); bf::tell(s, c, x, bf::Borrow, 60, bf::Busy(-1)); bf::inside::Seen e; CHECK(bf::inside::find(s, x.sort, 2, x.sameLent, e) >= 0 && bf::inside::onlyWaited(e) && e.since == 2 && near(asks(s, cpu, 10, 100).lentMs, 10, 0.1)); }
    // (a block that takes longer than 0 where both wait: found out, and tried again as reads as with 0 make up for it)
    for(const double block : {130., 200.}){ bf::State s; std::string h; double t = 0; for(int i = 0; i < 400; i++){ const bf::Answer x = asks(s, cpu, 10, 100); CHECK(x.way || x.due || !std::strcmp(x.why, "not faster where it waits")); h += x.way ? 'w' : x.due ? 'c' : 'n'; t += x.way ? block + 50 : 150; if(x.way) bf::waited(s, x, block + 50); else bf::compared(s, &x, 1, 150, true); }
        CHECK(!runs(h).compare(0, 60, block < 150 ? "4w 9c 8w 2c 16w 1c 6w 4n 1w 13n 1w 13n 1w 13n 1w 13n 1w 13n 1w 13n" : "4w 9c 8w 2c 1w 2n 1w 43n 1w 43n 1w 43n 1w 43n 1w 43n 1w 43n 1w 43n 1w 43n", 60) && t < 1.05*150*400); }
    // (one that is faster there: never held up, also where the waits are uneven)
    { bf::State s; std::mt19937 g(5); int lent = 0; for(int i = 0; i < 1000; i++){ const bf::Answer x = asks(s, cpu, 10, 100); const double wait = 100.*(double)(g() % 1000)/1000; CHECK(x.way || x.due); lent += x.way; if(x.way) bf::waited(s, x, 10 + wait); else bf::compared(s, &x, 1, 100 + wait, true); } CHECK(lent > 900); }
    // (0 becomes faster behind steady waits, whatever was told before: seen within 200 reads)
    for(const int told : {0, 1, 5, 40}){ bf::State s; bf::tell(s, c, asks(s, cpu, 60, 100), bf::AsWithZero, 100); int n = 0, late = 0; for(int i = 0; i < 900; i++){ const double z = i < 300 ? 100 : 40; const bf::Answer x = asks(s, cpu, 60, 100); if(!x.way) bf::compared(s, &x, 1, z + 50, true); else if(n++ < told) bf::tell(s, c, x, bf::Borrow, 60); else bf::waited(s, x, 60 + 50); late += x.way && i >= 500; } CHECK(n > 200 && late < 40); }
    // (one that stood still does not end it: it counts as five; two do. Then only for a content whose last loan waited: not for one told since, nor another of the sort; one never lent waits too)
    { bf::State s; bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 150, false); bf::waited(s, x, 1e6); x = asks(s, cpu, 10, 100); CHECK(x.way); bf::waited(s, x, 1e6); x = asks(s, cpu, 10, 100); CHECK(!x.way && !x.due && !std::strcmp(x.why, "not faster where it waits"));
      const bf::Answer never = asks(s, cpu, 14, 140); CHECK(never.sort == x.sort && !std::strcmp(never.why, "not faster where it waits")); const bf::Answer y = asks(s, cpu, 20, 200); bf::tell(s, c, y, bf::Borrow, 20); CHECK(asks(s, cpu, 20, 200).way && !asks(s, cpu, 10, 100).way); bf::tell(s, c, x, bf::Borrow, 10); CHECK(asks(s, cpu, 10, 100).due);
      // (the other way of 0 has waits of its own; and it ends: each read as with 0 makes up for 1/64)
      CHECK(!s.waits[x.sort][cpu ? 1 : 0].load() && s.waits[x.sort][cpu ? 0 : 1].load()); x = asks(s, cpu, 10, 100); bf::waited(s, x, 150); int n = 0; for(; n < 500; n++){ const bf::Answer z = asks(s, cpu, 10, 100); if(z.way || z.due) break; bf::compared(s, &z, 1, 150, true); } CHECK(n == 128 || n == 129); }
    // (nothing to hold them against: only counted)
    { bf::State s; for(int i = 0; i < 3; i++){ const bf::Answer x = asks(s, cpu, 10, 100); CHECK(x.way); bf::waited(s, x, 1e6); CHECK(!s.waits[x.sort][cpu ? 0 : 1].load()); } }
    // (a comparison goes on while it takes less than those before by a fifth, eight times at most)
    { bf::State s; for(int i = 0; i < 40; i++){ const bf::Answer x = asks(s, cpu, 10, 100); if(x.way) bf::waited(s, x, 200); else bf::compared(s, &x, 1, 1000, true); } for(int i = 0; i < 40 && !asks(s, cpu, 10, 100).due; i++) bf::waited(s, asks(s, cpu, 10, 100), 200); int n = 0; for(; n < 40; n++){ const bf::Answer x = asks(s, cpu, 10, 100); if(!x.due) break; bf::compared(s, &x, 1, 150, true); } CHECK(n == 9); }
    // (a second try that waited was made: the next after as many reads as after one told in vain)
    { bf::State s; bf::tell(s, c, asks(s, cpu, 60, 100), bf::AsWithZero, 100); bf::tell(s, c, asks(s, cpu, 60, 100), bf::Borrow, 103); std::vector<int> at; for(int i = 1; i <= 90; i++){ const bf::Answer x = asks(s, cpu, 60, 100); if(x.second){ at.push_back(i); bf::waited(s, x, 110); } else{ bf::compared(s, &x, 1, -1, false); bf::tell(s, c, x, bf::AsWithZero, 100); } } CHECK(at.size() >= 4 && at.size() <= 5 && at[0] == 17 && at[1] == 34); }
    // (an answer nothing is learnt from: nothing; fixed times, for tests: in place of a time, never of none)
    { bf::State s; const bf::Answer none = bf::Answer(); bf::waited(s, none, 50); CHECK(!s.reads.load()); bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 100, true); s.fixTimes(100, 300); bf::waited(s, x, 100); const uint32_t w = s.waits[x.sort][cpu ? 0 : 1].load(); CHECK(near(bf::inside::unpackWaits(w).over, 2, 0.01)); bf::waited(s, x, -1); CHECK(s.waits[x.sort][cpu ? 0 : 1].load() == w); bf::compared(s, &x, 1, 900, true); CHECK(near(bf::inside::unpackWaits(s.waits[x.sort][cpu ? 0 : 1].load()).mean, 1, 0.01)); }
    // (reset, as in a child of fork(): nothing of it left)
    { bf::State s; const bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 150, true); bf::waited(s, x, 500); s.reset(); for(const auto &p : s.waits) for(const auto &w : p) CHECK(!w.load()); for(const auto &w : s.seen) CHECK(!w.load()); CHECK(!bf::inside::load(s, x.sort, 2).count); }
    }
    // (the packed word: each number for itself, whatever the others are)
    for(const double mean : {0., 0.001, 1., 17.3, 63.9, 1e9}) for(const double over : {0., 1./64, 5.984375, 6., 63.9, 1e9}) for(const unsigned n : {0u, 1u, 7u, 8u}){ const bf::inside::Waits w = {mean, over, n}, v = bf::inside::unpackWaits(bf::inside::pack(w)); CHECK(v.n == n && std::fabs(v.mean - (mean < 63.9 ? mean : 63.9)) < 0.001 && std::fabs(v.over - (over < 63.9 ? over : 63.9)) < 0.01); }
}

// State::untold and State::waits against plain numbers kept apart, for each sort and way of 0: made-up programs of several contents, sizes and sorts, whose reads are told, wait, fail, go another way or are refused in any order
struct Plain { unsigned count = 0, atCount = 0, blind = 0, tries = 0, doubled = 0, n = 0; double mean = 0, over = 0; };
static double steps(const double v, const double by){ return std::floor((v < 63.9 ? v : 63.9)*by + 0.5)/by; }
static void words(){
    long ends = 0, most = 0, wraps = 0;
    for(int life = 0; life < 400; life++){
        std::mt19937 g((unsigned)life + 1); const auto u = [&]{ return g()/4294967296.; }; static bf::State s; s.reset(); std::vector<Plain> m(128);
        const int sorts = 1 + (int)(g() % 3), contents = 1 + (int)(g() % 6), sizes = 1 + (int)(g() % 3); const double pD = life ? u() : 0.1, pF = life && u() < 0.3 ? u() : u()*0.1, pO = u() < 0.3 ? u() : 0, pR = !life ? 0.9 : u() < 0.3 ? u()*0.5 : 0, pW = u(); const bool cpu = g() % 2;
        double tz[6]; for(double &t : tz) t = 10 + 400*u();
        for(int i = 0, N = life ? 2000 : 250000; i < N; i++){
            const int k = (int)(g() % (unsigned)contents); bf::Answer x[3]; bf::Batch p[3]; bool any = false; int told = -1, due = -1;
            for(int j = 0; j < sizes; j++){
                p[j].decoded = 64e6/(1 << j); p[j].times = 1 << j; p[j].stored = 32e6/(1 << j); p[j].frames = 64./(1 << j); bf::Question q; q.own.batches = &p[0]; q.own.count = 1; q.lent.batches = &p[j]; q.lent.count = 1; q.cpus = 8; q.zeroOnCpu = cpu;
                q.given.zeroMs = tz[k]; q.given.zeroHostMs = 1; q.given.lentMs = tz[k]*(0.3 + 0.2*j); q.given.content = k % sorts; q.given.measured = true; x[j] = bf::ask(s, c, q); if(x[j].way == bf::Borrow && told < 0) told = j; if(x[j].due && due < 0) due = j; any = any || x[j].due;
                // (compared takes the first due one: what it uses is the same in all)
                CHECK(x[j].sort == x[0].sort && x[j].sameZero == x[0].sameZero && x[j].times == x[0].times && x[j].rawZeroMs == x[0].rawZeroMs && x[j].toldZeroMs == x[0].toldZeroMs && x[j].zeroOnCpu == x[0].zeroOnCpu); }
            const int sort = x[0].sort, way = cpu ? 0 : 1; Plain &n = m[(size_t)(sort*2 + way)]; const bool holds = n.atCount == n.count % 65536;
            const unsigned saw = bf::inside::untoldOf(s, sort, way, bf::inside::load(s, sort, way).count); const bf::inside::Waits w = bf::inside::unpackWaits(s.waits[sort][way].load());
            if(saw != ((holds ? n.blind : 0) << 10 | n.tries << 4 | (holds ? n.doubled : 0)) || w.n != n.n || std::fabs(w.mean - n.mean) > 1e-9 || std::fabs(w.over - n.over) > 1e-9){ CHECK(!"the words differ from the plain numbers"); std::printf("life %d read %d: %04x, blind %u tries %u doubled %u; waits %u %.4f %.4f, %u %.4f %.4f\n", life, i, saw, n.blind, n.tries, n.doubled, w.n, w.mean, w.over, n.n, n.mean, n.over); break; }
            const double Z = tz[k]*(0.8 + 0.3*u()), L = tz[k]*(0.2 + 0.4*u());
            if(told >= 0 && u() >= pR && !(due >= 0 && x[due].lentMs < x[told].lentMs)){
                if(u() >= pW){ bf::tell(s, c, x[told], bf::Borrow, L); continue; }
                const double ms = L*(1 + 8*u()*u()*u()*8); bf::waited(s, x[told], ms); if(n.n){ const double r = ms/(x[told].rawZeroMs*n.mean); n.over = steps(std::max(0., n.over + std::min(r, 5.) - 1), 64); } continue; }
            const double r = u(); const bool fail = r < pF, waits = !fail && u() < pD, other = !fail && !waits && u() < pO, tells = !fail && !waits && !other; const double ms = fail || tells ? -1 : Z*(1 + 2*u())*(u() < 0.02 ? 30 : 1);
            const bool known = n.n >= 8, less = n.n && ms > 0 && ms/x[0].rawZeroMs < 0.8*n.mean;
            if(any){ if(!holds){ n.blind = n.doubled = 0; n.atCount = n.count % 65536; } if(ms < 0) n.blind = std::min(n.blind + 1, 63u); else if(waits && (!known || n.tries < (2u >> n.doubled) || (less && n.tries < 8))) n.tries++; else{ n.blind = n.tries = 0; n.doubled = std::min(n.doubled + 1, 5u); ends++; } most = std::max(most, (long)n.tries); }
            if(ms > 0){ const double v = ms/x[0].rawZeroMs; n.n = std::min(n.n + 1, 8u); n.mean += ((n.n > 1 ? std::min(v, 5*n.mean) : v) - n.mean)/n.n; n.mean = steps(n.mean, 1024); }
            n.over = steps(std::max(0., n.over - 1./64), 64);
            bf::compared(s, x, sizes, ms, waits); if(tells){ bf::tell(s, c, x[due >= 0 ? due : told >= 0 ? told : 0], bf::AsWithZero, Z); n.count++; wraps += n.count % 65536 == 0; } } }
    CHECK(ends > 1000 && most == 8 && wraps > 0);
}

int main(){ rows(); more(); tries(); sizes(); loans(); words(); std::printf("%d checks, %d failed\n", done, bad); return bad != 0; }
