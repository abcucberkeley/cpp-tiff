// The answers ask must give, whatever the constants: order of the tests, numbers that are none, a first read
#define BORROWFORECAST_NAMESPACE check_forecast
#include "borrowforecast.h"
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>
#include <type_traits>
#include <utility>
namespace bf = check_forecast;
static int bad = 0, done = 0;
#define CHECK(c) do{ done++; if(!(c)){ bad++; std::printf("FAILED line %d: %s\n", __LINE__, #c); } }while(0)
static double more1(const double a, const double b){ return a > b ? a : b; }
// (whether tell takes a T in the place of busy: a Busy, and no plain number. Versions 1 to 5 had another time there)
template<class T> static auto takes(int) -> decltype(bf::tell(std::declval<bf::State&>(), std::declval<const bf::Constants&>(), std::declval<const bf::Answer&>(), bf::Borrow, 1.0, std::declval<T>()), std::true_type());
template<class T> static std::false_type takes(...);
static_assert(decltype(takes<bf::Busy>(0))::value && !decltype(takes<double>(0))::value && !decltype(takes<int>(0))::value && !decltype(takes<float>(0))::value, "tell must not take a plain number as its sixth argument");
// (c with the CPU's prices such that 0 is forecast to take ms)
static bf::Constants cpuTakes(const bf::Constants &c, const bf::Question &q, const double ms){
    double lo = 0, hi = 1e4; bf::Constants r = c; const bf::State none;
    for(int i = 0; i < 200; i++){ const double f = 0.5*(lo + hi); r.cpuByte = f*c.cpuByte; r.cpuLiteral = f*c.cpuLiteral; r.cpuSequence = f*c.cpuSequence; r.cpuCopied = f*c.cpuCopied; r.cpuFrameUs = f*c.cpuFrameUs; (bf::ask(none, r, q).rawZeroMs < ms ? lo : hi) = f; }
    return r;
}
int main(){
    // a frame of one block of 1000 bytes stored unchanged: magic, single segment with a 2-byte size, block header
    std::vector<uint8_t> f = {0x28, 0xB5, 0x2F, 0xFD, 0x60, (uint8_t)((1000 - 256) & 255), (uint8_t)((1000 - 256) >> 8)};
    const uint32_t h = 1 | 0 << 1 | 1000 << 3;
    f.push_back(h & 255); f.push_back(h >> 8 & 255); f.push_back(h >> 16 & 255);
    f.resize(f.size() + 1000, 7);
    bf::Work w;
    CHECK(bf::addFrame(w, f.data(), f.size(), 1000) && w.known && w.copied == 1000 && w.frames == 1 && w.mostCopied == 1000);
    { bf::Work x; CHECK(!bf::addFrame(x, f.data(), f.size(), 1001) && !x.known); }
    { bf::Work x; CHECK(!bf::addFrame(x, f.data(), f.size() - 1, 1000) && !x.known); }
    { bf::Work x; CHECK(!bf::addFrame(x, nullptr, 100, 1000) && !x.known); }
CHECK(bf::workBytes(w, 6000, 5) == 248 && bf::workBytes(w, 5300, 5) == 248 && bf::workBytes(w, 6100, 5) == 255);
    CHECK(bf::workBytes(w, 6200, 5) == 383 && bf::workBytes(w, 6200, 1000) == 1000 && bf::workBytes(bf::Work(), 6000, 77) == 0);
    { bf::Work x = w; x.known = false; CHECK(bf::workBytes(x, 6000, 77) == 0); }
    for(int i = 0; i < 2; i++){ bf::Work x; const bf::ProbeFrame &y = bf::probe()[i]; CHECK(bf::addFrame(x, y.bytes, y.size, y.decoded)); CHECK(bf::probeBytes(6000, i) == (i ? 807u : 11726u)); }
    CHECK(bf::probeBytes(6000, 2) == 11726 + 807 - 48 && bf::probeBytes(6100, 2) == 11726 + 807 - 48 + 7 && !bf::probeBytes(6200, 2) && !bf::probeBytes(0, 0) && !bf::probeBytes(6000, 3));
    {   // (the builds tried: each with its version and no other; not one off, none, or one not compared)
        const struct { unsigned version; uint64_t build; } B[] = {{5100, 0x970ecb529e62cb37u}, {5200, 0x2cc5c4f24aa0cd2eu}, {5300, 0x3692c98defedc010u}, {6000, 0xa1bdce9583047149u}, {6100, 0x40581269dad28d47u}};
        for(const auto &b : B){ for(const auto &o : B) CHECK(bf::versionTried(o.version, b.build) == (o.version == b.version ? b.version : 0)); CHECK(!bf::versionTried(b.version, 0) && !bf::versionTried(0, b.build) && !bf::versionTried(b.version, b.build ^ 1) && !bf::versionTried(b.version, 0x02923c2c0a26f386u)); }
        { bf::Work v; CHECK(bf::addFrame(v, bf::probe()[0].bytes, bf::probe()[0].size, bf::probe()[0].decoded)); CHECK(bf::workBytes(v, 6100, 5) == 11733 && bf::workBytes(v, 0, 5) == 11733 + 5867 && bf::workBytes(v, 0, 20000) == 20000 && bf::workBytes(v, 7000, 5) == 17600 && !bf::probeBytes(0, 0)); }
        for(int stop = 1; stop <= 12; stop++){       // (a caller that cannot read the file any more, at each of its reads: the frame's head, five blocks, three heads of sequences: 9 in all)
            const bf::ProbeFrame &p = bf::probe()[0]; bf::Work v; int n = 0;
            const bool ok = bf::addFrameAt(v, [&](const uint64_t from, size_t, uint8_t*) -> const uint8_t* { return ++n == stop ? nullptr : p.bytes + from; }, p.size, p.decoded);
            CHECK(ok == (stop > 9) && v.known == ok && v.frames == (ok ? 1u : 0u) && n == (stop < 9 ? stop : 9)); }
        CHECK(bf::probeBytes(5100, 0) == 11726 && bf::probeBytes(5200, 1) == 807); }
    bf::Constants k; k.batch = 10; k.allBytes = 0.01; k.cpuByte = 1; k.cpuCopied = 1; k.fixedMs = k.lentMs = 0.1;
    bf::Batch own, lent; own.decoded = lent.decoded = 1e6; own.stored = lent.stored = 1e6; own.frames = lent.frames = 100; own.times = 8; lent.decoded = lent.stored = 8e6; lent.frames = 800;
    bf::Question q; q.work = &w; q.cpus = 4; q.own.batches = &own; q.own.count = 1; q.lent.batches = &lent; q.lent.count = 1;
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    { bf::State s; const bf::Answer x = bf::ask(s, k, q); CHECK(std::fabs(x.rawLentMs - (k.fixedMs + k.lentMs + bf::planMs(k, w, q.lent, q.cpus, 0))) < 1e-9 && bf::cpuMs(k, w, 8e6, 800, 4) > 0); }
    { bf::State s; const bf::Answer a = bf::ask(s, k, q); CHECK(a.way == bf::Borrow && a.zeroMs > 2*a.lentMs); }              // (two GPU ways, 8 prices against 1: the first read)
    { bf::State s; bf::Question p = q; own.times = 1; own.decoded = own.stored = 8e6; k.lentMs = 5; const bf::Answer a = bf::ask(s, k, p); CHECK(a.way == bf::AsWithZero); own.times = 8; own.decoded = own.stored = 1e6; k.lentMs = 0.1; }
    { bf::State s; bf::Question p = q; p.zeroOnCpu = true; k.cpuCopied = 1000; const bf::Answer a = bf::ask(s, k, p); CHECK(a.way == bf::AsWithZero && !std::strcmp(a.why, "the first read")); k.cpuCopied = 1; }
    { bf::State s; bf::Question p = q; bf::Work x; x.known = false; p.work = &x; CHECK(bf::ask(s, k, p).way == bf::AsWithZero); p.zeroFails = true; CHECK(bf::ask(s, k, p).way == bf::Borrow);
      p.work = nullptr; CHECK(bf::ask(s, k, p).way == bf::Borrow); p.zeroFails = false; CHECK(bf::ask(s, k, p).way == bf::AsWithZero); }
    for(int side = 0; side < 2; side++) for(int what = 0; what < 14; what++) for(int fails = 0; fails < 2; fails++) for(int cpu = 0; cpu < 2; cpu++){
        bf::State s; bf::Question p = q; p.zeroFails = fails; p.zeroOnCpu = cpu; bf::Batch b = side ? lent : own; bf::Plan &pl = side ? p.lent : p.own; pl.batches = &b;
        double* const v[3] = {&b.stored, &b.decoded, &b.frames};
        if(what < 9) *v[what/3] = what%3 == 0 ? nan : what%3 == 1 ? inf : -1; else if(what == 9) pl.count = 0; else if(what == 10) pl.batches = nullptr; else if(what == 11) b.times = 0; else if(what == 12) pl.inFlight = 0; else pl.inFlight = 9;
        const bf::Answer a = bf::ask(s, k, p);
        if(side) CHECK(a.way == bf::AsWithZero); else if(fails) CHECK(a.way == bf::Borrow); else CHECK(a.way == bf::AsWithZero);
    }
    for(double v : {nan, inf, -1.0}) for(int which = 0; which < 2; which++){ bf::State s; bf::Question p = q; (which ? p.again : p.afterBytes) = v; CHECK(bf::ask(s, k, p).way == bf::AsWithZero); }
    for(double v : {nan, inf, -1.0, 0.0}){ bf::State s; bf::Answer a = bf::ask(s, k, q); bf::tell(s, k, a, a.way, v); CHECK(s.reads.load() == 0); }
    { bf::State s; bf::Constants c = k; c.batch = 0; CHECK(bf::ask(s, c, q).way == bf::AsWithZero); bf::Question p = q; p.zeroFails = true; CHECK(bf::ask(s, c, p).way == bf::Borrow); }
    { bf::State s; bf::Constants c = k; c.batch = nan; CHECK(bf::ask(s, c, q).way == bf::AsWithZero); }
    { bf::State s; s.fixTimes(5, 50); for(int i = 0; i < 200; i++){ const bf::Answer a = bf::ask(s, k, q); bf::tell(s, k, a, a.way, 1); } CHECK(bf::ask(s, k, q).way == bf::AsWithZero); }   // (fixed: borrowing is slow)
    { bf::State s; s.fixTimes(50, 5); int n = 0; for(int i = 0; i < 200; i++){ const bf::Answer a = bf::ask(s, k, q); n += a.way; bf::tell(s, k, a, a.way, 1); } CHECK(n > 180); }
    { bf::State s; bf::foundNothing(s, 1000); bf::Answer x = bf::ask(s, k, q); CHECK(x.way == bf::AsWithZero); bf::Question p = q; p.zeroFails = true; CHECK(bf::ask(s, k, p).way == bf::Borrow);
      for(int i = 0; i < 2000 && x.way == bf::AsWithZero; i++){ bf::tell(s, k, x, x.way, x.rawZeroMs); x = bf::ask(s, k, q); } CHECK(x.way == bf::Borrow && s.spentUs.load() > 49e6); }   // (much lost: as with 0 until 2 % of the time spent reading covers it)
    { bf::State s; for(double v : {nan, inf, -1.0, 0.0}) bf::foundNothing(s, v); CHECK(s.lostUs.load() == 0); }
    {   // (rawZeroMs: the same whatever was learnt, whatever is on offer, whatever the answer)
        bf::State empty, full; const double raw = bf::ask(empty, k, q).rawZeroMs; CHECK(raw > 0);
        for(int i = 0; i < 300; i++){ const bf::Answer x = bf::ask(full, k, q); CHECK(x.rawZeroMs == raw); bf::tell(full, k, x, i % 3 ? bf::Borrow : bf::AsWithZero, 3 + i % 17); }
        bf::Question p = q; p.lent.count = 0; bf::Answer x = bf::ask(full, k, p); CHECK(x.way == bf::AsWithZero && x.rawZeroMs == raw && x.rawLentMs == 0 && !x.counts);     // (no block at all)
        p = q; p.zeroFails = true; CHECK(bf::ask(full, k, p).rawZeroMs == raw); p = q; p.lent.inFlight = 1; CHECK(bf::ask(full, k, p).rawZeroMs == raw);
        CHECK(std::fabs(raw - k.fixedMs - q.again - bf::planMs(k, w, q.own, q.cpus, 0)) < 1e-9); }
    {   // (before: told, in all times, twice in none, nothing learnt from it: a program that walks its directories for 10 ms, or for 1 and 30 in turn, gets the answers of one that does not)
        bf::State s, t; bf::Question p = q; p.before = 10; const bf::Answer x = bf::ask(s, k, p), y = bf::ask(s, k, q);
        CHECK(std::fabs(x.rawZeroMs - y.rawZeroMs - 10) < 1e-9 && std::fabs(x.rawLentMs - y.rawLentMs - 10) < 1e-9 && x.sameZero == y.sameZero && x.sameLent == y.sameLent && x.toldZeroMs == 10 + q.again);
        for(int i = 0; i < 40; i++){ p.before = i % 2 ? 30 : 1; const bf::Answer u = bf::ask(s, k, p), v = bf::ask(t, k, q); const double z = 1.2*v.rawZeroMs, l = 0.6*v.rawZeroMs; bf::tell(s, k, u, u.way, p.before + (u.way ? l : z)); bf::tell(t, k, v, v.way, v.way ? l : z);
            if(i > 30) CHECK(std::fabs(u.zeroMs - p.before - v.zeroMs) < 0.02*v.zeroMs && u.sameZero == v.sameZero); }
        for(double e : {nan, inf, -1.0}){ p.before = e; const bf::Answer u = bf::ask(s, k, p); CHECK(u.way == bf::AsWithZero && !u.learns); } }
    {   // (the most that could be won, from sizes: no less than what this content wins by the constants; nothing for a small read with many threads)
        double dec = 0, fr = 0, st = 0; for(int i = 0; i < q.lent.count; i++){ const bf::Batch &b = q.lent.batches[i]; dec += b.decoded*b.times; fr += b.frames*b.times; st += b.stored*b.times; }
        for(int cpu = 0; cpu < 2; cpu++){ bf::Question p = q; p.zeroOnCpu = cpu; bf::State s; const bf::Answer x = bf::ask(s, k, p); CHECK(bf::mostGainMs(k, st, dec, fr, p.cpus, cpu, p.own, p.lent) >= x.rawZeroMs - x.rawLentMs); }
        bf::Batch l; l.decoded = 14.7e6; l.stored = 7e6; l.frames = 28; bf::Plan one, none; one.batches = &l; one.count = 1; const bf::Constants c = bf::constantsFor(7, 1.335, false);
        CHECK(bf::mostGainMs(c, 2e6, 4.2e6, 8, 16, true, none, one) < 0.5 && bf::mostGainMs(c, 7e6, 14.7e6, 28, 1, true, none, one) > 5 && bf::mostGainMs(c, 7e6, 14.7e6, 28, 1, false, none, one) == 0 && bf::mostGainMs(c, 7e6, 14.7e6, 28, 1, true, none, none) == 0);
        for(double v : {nan, inf, -1.0}){ CHECK(bf::mostGainMs(c, v, 14.7e6, 28, 1, true, none, one) == 0 && bf::mostGainMs(c, 7e6, v, 28, 1, true, none, one) == 0 && bf::mostGainMs(c, 7e6, 14.7e6, v, 1, true, none, one) == 0); } }
    {   // (no more threads than units: 4 strips with 16 CPUs take what they take with 4; 16 frames in 4 chunks too. Many strips: as before, within half a strip a thread)
        const double dec = 32e6, z16 = bf::cpuMs(k, w, dec, 4, 16), z4 = bf::cpuMs(k, w, dec, 4, 4), c = bf::cpuMs(k, w, dec, 16, 16, 4), c4 = bf::cpuMs(k, w, dec, 16, 4, 4), up = dec/(k.uploadGBs*1e6);
        CHECK(z16 == z4 && c == c4 && bf::cpuMs(k, w, dec, 16, 16) < c && bf::cpuMs(k, w, dec, 1, 16) == bf::cpuMs(k, w, dec, 1, 1));
        const double many = bf::cpuMs(k, w, dec, 1024, 8) - up, one = (bf::cpuMs(k, w, dec, 1024, 1) - up)/std::pow(8., k.cpuPower); CHECK(many > one && many < 1.01*one);
        bf::Batch x; x.decoded = 16e6; x.stored = 8e6; x.frames = 64; bf::Plan p; p.batches = &x; p.count = 1; const double a = bf::planMs(k, w, p, 16, 0); x.units = 64; CHECK(bf::planMs(k, w, p, 16, 0) == a); x.units = 2; CHECK(bf::planMs(k, w, p, 16, 0) == bf::planMs(k, w, p, 2, 0) && bf::planMs(k, w, p, 2, 0) > a);
        for(double v : {nan, inf, -1.0}){ x.units = v; bf::Question g = q; g.lent = p; bf::State s; CHECK(bf::ask(s, k, g).way == bf::AsWithZero); } }
    {   // (a first read where 0 decodes on the CPU: only on a card that was measured, only where it is told far less; then compared after 4)
        bf::Question p = q; p.zeroOnCpu = true; bf::Constants d = k; d.measured = true; bf::State s; CHECK(bf::ask(s, d, p).way == bf::AsWithZero); d.cpuByte = d.cpuCopied = d.cpuLiteral = 1000; const bf::Answer a = bf::ask(s, d, p);
        CHECK(a.way == bf::Borrow && a.rawLentMs*d.firstMargin < a.rawZeroMs && a.zeroMs == a.rawZeroMs && a.lentMs == a.rawLentMs);
        bf::Constants e = d; e.measured = false; CHECK(bf::ask(s, e, p).way == bf::AsWithZero && !std::strcmp(bf::ask(s, e, p).why, "the first read")); e = d; e.firstMargin = 1e6; CHECK(bf::ask(s, e, p).way == bf::AsWithZero); e.firstMargin = 0.99*a.rawZeroMs/a.rawLentMs; CHECK(bf::ask(s, e, p).way == bf::Borrow); e.firstMargin = 1.01*a.rawZeroMs/a.rawLentMs; CHECK(bf::ask(s, e, p).way == bf::AsWithZero);
        bf::State t; int borrowed = 0; for(int i = 0; i < 10; i++){ const bf::Answer x = bf::ask(t, d, p); if(x.way != bf::Borrow){ CHECK(!std::strncmp(x.why, "to compare with", 15)); break; } borrowed++; bf::tell(t, d, x, x.way, x.rawLentMs); } CHECK(borrowed == 4 && t.lostUs.load() == 0);
        bf::State u; const bf::Answer x = bf::ask(u, d, p); bf::tell(u, d, x, bf::Borrow, 2*x.rawZeroMs); CHECK(bf::ask(u, d, p).way == bf::AsWithZero && (double)u.lostUs.load() > 1e3*x.rawZeroMs);
        }
    {   // (cards: those measured; another gets the nearest's prices, tries again later, and is not taken as measured)
        const struct { int major; double ghz; } M[4] = {{7, 1.335}, {8, 1.41}, {8, 2.715}, {10, 1.965}};
        for(int i = 0; i < 4; i++){ const bf::Constants c = bf::constantsFor(M[i].major, M[i].ghz, false); CHECK(c.measured && c.retry == 8 && c.batch > 0 && c.cpuByte > 0 && c.further > 0 && c.further <= c.sequences && c.uploadGBs > 1); CHECK(bf::constantsFor(M[i].major, 1.01*M[i].ghz, true).measured);
            for(int j = 0; j < i; j++) CHECK(bf::constantsFor(M[j].major, M[j].ghz, false).literals != c.literals); }
        const struct { int major; double ghz; int like; } U[7] = {{8, 1.98, 1}, {8, 2.3, 2}, {9, 1.98, 2}, {9, 1.41, 2}, {12, 2.4, 3}, {6, 0, 0}, {7, 1.7, 0}};
        for(const auto &u : U){ const bf::Constants c = bf::constantsFor(u.major, u.ghz, false), m = bf::constantsFor(M[u.like].major, M[u.like].ghz, false); CHECK(!c.measured && c.retry == 8 && c.literals == m.literals && c.sequences == m.sequences && c.cpuByte == m.cpuByte); } }
    {   // (sequences of further blocks: at their own price; frames of one block at the first's alone)
        bf::Constants c; c.batch = 1; c.sequences = 2; c.further = 0.5; c.ghz = 1; bf::Work x; x.known = true; x.frames = 1; x.decoded = x.mostDecoded = 131072; x.sequences = x.mostSequences = 8000; bf::Batch b; b.decoded = 131072; b.stored = 1; b.frames = 1;
        CHECK(std::fabs(bf::inside::batchMs(c, x, b, 0) - 17) < 1e-9); x.decoded = x.mostDecoded = b.decoded = 4*131072; CHECK(std::fabs(bf::inside::batchMs(c, x, b, 0) - (1 + 2*2 + 0.5*6)) < 1e-9); }
    {   // (beside work of the program: max(busy, t0 - d) + d. The plan's own form gives it: a batch that may not start before the work ends)
        CHECK(bf::besideMs(20, 9, 0) == 20 && bf::besideMs(20, 9, 9) == 20 && bf::besideMs(20, 9, 10) == 21 && bf::besideMs(20, 9, 100) == 111 && bf::besideMs(20, 0, 5) == 25 && bf::besideMs(20, 20, 30) == 30);
        for(int n = 1; n <= 9; n += 4) for(int two = 1; two <= 2; two++) for(int o = 0; o < 2; o++){ bf::Constants c = bf::constantsFor(7, 1.335, o); bf::Batch b; b.decoded = 32e6; b.stored = 20e6; b.frames = 64; b.times = n; bf::Plan p; p.batches = &b; p.count = 1; p.inFlight = two; double host = -1, h2 = -1;
            const double t0 = bf::planMs(c, w, p, 4, 0, &host), first = c.eachMs + 20e6/(c.readGBs*1e6*std::pow(4., c.readPower)) + 64*c.readFrameUs/4e3; CHECK(host >= first && host < t0 && t0 == bf::planMs(c, w, p, 4, 0)); if(n == 1) CHECK(std::fabs(host - first - 20e6/(c.uploadGBs*1e6)) < 1e-9);
            for(double B : {0.5*host, host, 3*t0}){ const double real = bf::inside::planFrom(c, w, p, 4, 0, B); CHECK(real <= bf::besideMs(t0, host, B) + 1e-6 && real >= more1(t0, B) - 1e-9); if(B > 2*t0) CHECK(std::fabs(real - bf::besideMs(t0, host, B)) < 1e-6); }
            c.uploadsBeside = false; bf::planMs(c, w, p, 4, 0, &h2); CHECK(h2 <= host && std::fabs(h2 - (n == 1 ? first : h2)) < 1e-9); }
        double host = 0, one = 0; const double all = bf::cpuMs(k, w, 256e6, 512, 2, 0, &host), small = bf::cpuMs(k, w, 32e6, 64, 2, 0, &one); CHECK(small > one && std::fabs(small - one - 32e6/(k.uploadGBs*1e6)) < 1e-9 && host > 0 && host < all/1.5); }
    {   // (asked of a busy stream: how long, from the last three that saw work, the longest; none yet: as with 0. An empty stream forgets nothing and adds nothing)
        bf::State s; bf::Question p = q; p.busyMs = -1; bf::Answer x = bf::ask(s, k, p); CHECK(x.way == bf::AsWithZero && x.counts && x.learns && x.busyMs == -1 && x.rawZeroMs == bf::ask(s, k, q).rawZeroMs && !std::strcmp(x.why, "the program's own work not timed yet"));
        bf::Question fails = p; fails.zeroFails = true; CHECK(bf::ask(s, k, fails).way == bf::Borrow);
        const double seen[6] = {30, 80, 10, 5, 4, 3}, longest[6] = {30, 80, 80, 80, 10, 5};
        for(int i = 0; i < 6; i++){ x = bf::ask(s, k, p); bf::tell(s, k, x, x.way, x.rawZeroMs + seen[i], bf::Busy(seen[i])); CHECK(std::fabs(bf::ask(s, k, p).busyMs - longest[i]) < 0.07); }
        bf::tell(s, k, x, x.way, x.rawZeroMs, bf::Busy(0)); CHECK(std::fabs(bf::ask(s, k, p).busyMs - 5) < 0.07); const unsigned n = s.reads.load(); const auto known = [&]{ double v = 0; for(int way = 1; way < 3; way++){ const bf::inside::Learnt e = bf::inside::load(s, x.sort & 63, way); v = 64*v + e.off + e.least + e.n; } return v; }; const double was = known();
        x = bf::ask(s, k, p); bf::tell(s, k, x, x.way, 500, bf::Busy(-1)); CHECK(s.reads.load() == n + 1 && known() == was && std::fabs(bf::ask(s, k, p).busyMs - 5) < 0.07);     // (not timed: counted, nothing learnt but the most it can be)
        p.busyMs = 25; CHECK(bf::ask(s, k, p).busyMs == 25); for(double v : {nan, inf}){ p.busyMs = v; CHECK(bf::ask(s, k, p).way == bf::AsWithZero); bf::State t; x = bf::ask(t, k, q); bf::tell(t, k, x, x.way, 5, bf::Busy(v)); CHECK(t.busy.load() == 0); }
        s.reset(); CHECK(s.busy.load() == 0); }
    {   // (long work makes both ways alike but for what is left of each after it: the difference is told as that, and turned round where the way of 0 has more to do before it needs the GPU)
        bf::State s; bf::Question p = q; p.zeroOnCpu = true; bf::Constants c = k; c.measured = true; c.cpuByte = c.cpuCopied = 20; c.batch = 40; c.fixedMs = 0; c.uploadGBs = 10; const bf::Answer e = bf::ask(s, c, p); CHECK(e.rawZeroMs > e.rawLentMs); p.busyMs = 500; const bf::Answer b = bf::ask(s, c, p);
        CHECK(b.zeroMs < b.lentMs && b.way == bf::AsWithZero && b.rawZeroMs == e.rawZeroMs && std::fabs(b.zeroMs - 500 - (e.rawZeroMs - e.hostZeroMs)) < 1e-6 && std::fabs(b.lentMs - 500 - (e.rawLentMs - e.hostLentMs)) < 1e-6); }
    {   // (what is learnt is the way's own time: a program of the same read, every other one beside 40 ms of work, learns what one without work learns, and its account does not count the work)
        bf::State s, t; int bs = 0, bt = 0; for(int i = 0; i < 60; i++){ bf::Question p = q; const double B = i % 2 ? 40 : 0; p.busyMs = B > 0 ? -1 : 0; const bf::Answer x = bf::ask(s, k, p), y = bf::ask(t, k, q); const double slow = 1.25;
            const double ms = x.way ? bf::besideMs(slow*x.rawLentMs, slow*x.hostLentMs, B) : bf::besideMs(slow*x.rawZeroMs, slow*x.hostZeroMs, B); bf::tell(s, k, x, x.way, ms, bf::Busy(B)); bf::tell(t, k, y, y.way, slow*(y.way ? y.rawLentMs : y.rawZeroMs)); if(i % 2 == 0) bs += x.way; bt += y.way;
            if(i == 59) CHECK(std::fabs(bf::ask(s, k, q).zeroMs/bf::ask(t, k, q).zeroMs - 1) < 0.03 && std::fabs(bf::ask(s, k, q).lentMs/bf::ask(t, k, q).lentMs - 1) < 0.03); }
        CHECK(bs > 20 && bt > 40 && s.lostUs.load() < 20000); }
    {   // (what a try must promise: where 0 is the CPU's, 20 % by the forecast once 0 was timed; where it is the GPU's, it may be told 5 % slower)
        bf::Question p = q; p.zeroOnCpu = true; bf::State none; const double block = bf::ask(none, k, p).rawLentMs; const double by[4] = {0.93, 1.08, 1.2, 1.3};
        for(int g = 0; g < 4; g++){ const bf::Constants kk = cpuTakes(k, p, by[g]*block); CHECK(std::fabs(bf::ask(none, kk, p).rawZeroMs/(by[g]*block) - 1) < 1e-6); bf::State s; bool tried = false; for(int i = 0; i < 3; i++){ const bf::Answer x = bf::ask(s, kk, p); tried = tried || x.way; bf::tell(s, kk, x, bf::AsWithZero, by[g]*block); } CHECK(tried == (g == 3)); }
        const bf::Answer e = bf::ask(none, k, q); for(double over : {0.97, 1.03, 1.07}){ bf::Constants c = k; c.allowMs = 1e3; c.lentMs = k.lentMs + over*e.rawZeroMs - e.rawLentMs; bf::State s; const bf::Answer x = bf::ask(s, c, q); CHECK(x.way == bf::AsWithZero && !std::strcmp(x.why, "the first read")); bf::tell(s, c, x, x.way, x.rawZeroMs); CHECK((bf::ask(s, c, q).way == bf::Borrow) == (over < 1.05)); } }
    {   // (a first read where both ways are the GPU's: only where it is told faster by the library's margin, on any card; once a read went either way there is no first read any more, for no content)
        CHECK(k.firstMarginGpu == 2); bf::State none; const bf::Answer e = bf::ask(none, k, q); const double ratio = e.rawZeroMs/e.rawLentMs; CHECK(ratio > 1.2);
        for(int measured = 0; measured < 2; measured++) for(double by : {0.98, 1.02}){
            bf::Constants c = k; c.measured = measured != 0; c.firstMarginGpu = by*ratio; bf::State s; const bf::Answer x = bf::ask(s, c, q); CHECK((x.way == bf::Borrow) == (by < 1) && (by < 1) == !std::strcmp(x.why, "faster") && (by > 1) == !std::strcmp(x.why, "the first read") && x.learns && x.counts);
            bf::tell(s, c, x, x.way, x.way ? x.rawLentMs : x.rawZeroMs); const bf::Answer y = bf::ask(s, c, q); CHECK(y.way == bf::Borrow);
            bf::Work other = w; other.sequences = w.sequences/2; bf::Question p = q; p.work = &other; c.firstMarginGpu = 1e9; CHECK(std::strcmp(bf::ask(s, c, p).why, "the first read") != 0 && std::strcmp(bf::ask(s, c, q).why, "the first read") != 0);
            other = w; other.copied = other.filled = 0; other.literals = (bf::inside::sortOf(w, 1e6) / 16) == 1 ? 0 : w.decoded; CHECK(bf::inside::sortOf(other, 1e6) != bf::inside::sortOf(w, 1e6) && std::strcmp(bf::ask(s, c, p).why, "the first read") != 0);   // (another sort)
            bf::Question z = q; z.zeroFails = true; bf::State fresh; CHECK(bf::ask(fresh, c, z).way == bf::Borrow);
            for(double odd : {0.0, -3.0, 1e300}){ c.firstMarginGpu = odd; bf::State o; CHECK((bf::ask(o, c, q).way == bf::Borrow) == (odd < 1)); } }
        // (busy: the margin is on what the caller waits, so 500 ms of work leave nothing to be that much faster at)
        bf::Question p = q; p.busyMs = 500; CHECK(bf::ask(none, k, p).way == bf::AsWithZero); }
    {   // (0 by the CPU, once it was measured: the two constants for that take the place of unsure and hopeCpu, on a card that was measured; not set, or on another card: as before, whatever the order of reads)
        const bf::Constants unset; CHECK(unset.unsureOnce < -1 && unset.hopeCpuOnce < -1); const bf::Constants on = bf::constantsFor(8, 1.41, false); CHECK(on.unsureOnce == 0.30 && on.hopeCpuOnce == -0.10);
        for(const auto &c : {bf::constantsFor(7, 1.335, false), bf::constantsFor(8, 2.715, false), bf::constantsFor(10, 1.965, false), bf::constantsFor(8, 1.5, false), bf::constantsFor(9, 1.41, false)}) CHECK(c.unsureOnce < -1 && c.hopeCpuOnce < -1);
        bf::Question p = q; p.zeroOnCpu = true; bf::State none; const double block = bf::ask(none, k, p).rawLentMs;
        // told 15 % faster than what was measured: tried with -0.10, not with -0.20
        for(int g = 0; g < 6; g++){ bf::Constants c = k; c.measured = g != 1; c.allowMs = 1e3; if(g) c.hopeCpuOnce = -0.10; if(g == 2) c.hopeCpuOnce = nan; if(g == 3) c.hopeCpuOnce = -0.16; if(g == 4) c.hopeCpuOnce = -1.5; bf::State s; const bf::Answer x = bf::ask(s, c, p); CHECK(x.way == bf::AsWithZero && !std::strcmp(x.why, "the first read"));
            bf::tell(s, c, x, x.way, block/0.85); CHECK(bf::ask(s, c, p).way == bf::AsWithZero); bf::tell(s, c, bf::ask(s, c, p), bf::AsWithZero, block/0.85); CHECK((bf::ask(s, c, p).way == bf::Borrow) == (g == 5));   // (after the second, not the first)
            bf::Question gpu = q; bf::State t; bf::Constants d = c; d.firstMarginGpu = 1e9; const bf::Answer y = bf::ask(t, d, gpu); bf::tell(t, d, y, y.way, 0.97*y.rawLentMs); CHECK(bf::ask(t, d, gpu).way == bf::Borrow); }
        // (the allowance: what the block may cost at the most is exp(0.30) of its forecast instead of exp(0.52): 1.35 against 1.68)
        for(int g = 0; g < 5; g++){ bf::Constants c = cpuTakes(k, p, block/0.85); c.measured = g != 1; c.hopeCpu = -0.10; if(g) c.unsureOnce = 0.30; if(g == 2) c.unsureOnce = nan; if(g == 3) c.unsureOnce = -0.5; const double zero = block/0.85, low = zero*std::exp(-c.zeroSame); c.budget = 0; c.allowMs = 0.5*((std::exp(0.30) + std::exp(0.52))*block) - low; CHECK(c.allowMs > 0);
            bf::State s; bf::Constants e = c; e.trusted = 9; const bf::Answer x = bf::ask(s, e, p); bf::tell(s, e, x, x.way, zero); bf::tell(s, e, bf::ask(s, e, p), bf::AsWithZero, zero); const bf::Answer y = bf::ask(s, e, p); CHECK((y.way == bf::Borrow) == (g == 4) && (g == 4 || !std::strcmp(y.why, "not sure enough yet"))); }
        // (the two times of 0 apart: more than 10 % leaves it as before, whichever came first; a third close to the least settles it)
        for(double first : {0.85, 0.89, 0.92, 1.0, 1.08, 1.12, 1.2}){ bf::Constants c = k; c.measured = true; c.allowMs = 1e3; c.hopeCpuOnce = -0.10; bf::State s; const double t = block/0.83; bf::tell(s, c, bf::ask(s, c, p), bf::AsWithZero, first*t); bf::tell(s, c, bf::ask(s, c, p), bf::AsWithZero, t);
            const bool close = std::fabs(std::log(first)) < std::log(1.1), fast = first >= 0.93; const bool borrows = bf::ask(s, c, p).way == bf::Borrow; if(close && fast) CHECK(borrows); if(!close && first > 1) CHECK(!borrows);
            if(first > 1.1){ bf::tell(s, c, bf::ask(s, c, p), bf::AsWithZero, t); CHECK(bf::ask(s, c, p).way == bf::Borrow); } }
        // (unset against set to the same values: every answer the same, over mixed programs)
        for(int seed = 1; seed <= 20; seed++){ unsigned r = 7919u*seed; bf::Constants c = k, d = k; c.measured = d.measured = true; d.unsureOnce = d.unsure; d.hopeCpuOnce = d.hopeCpu; bf::State s, t; bool same = true;
            for(int i = 0; i < 200; i++){ r = r*1103515245u + 12345u; bf::Question z = q; z.zeroOnCpu = (r >> 16) % 4 != 0; bf::Batch o = own, l = lent; o.times = 1 + (r >> 18) % 9; l.times = 1 + (r >> 22) % 3; z.own.batches = &o; z.lent.batches = &l; const bf::Answer x = bf::ask(s, c, z), y = bf::ask(t, d, z); same = same && x.way == y.way && !std::strcmp(x.why, y.why);
                const double ms = (0.6 + ((r >> 8) % 100)/100.)*(x.way ? x.rawLentMs : x.rawZeroMs); bf::tell(s, c, x, x.way, ms); bf::tell(t, d, y, y.way, ms); } CHECK(same); } }
    {   // (what counts: every read the rule decided about; not one that would have failed)
        bf::State s; bf::Question p = q; bf::Work no; no.known = false; p.work = &no; bf::Answer x = bf::ask(s, k, p); CHECK(x.way == bf::AsWithZero && x.counts && !x.learns); bf::tell(s, k, x, x.way, 5); CHECK(s.reads.load() == 1 && s.spentUs.load() == 5000 && s.lostUs.load() == 0);
        p = q; p.zeroFails = true; x = bf::ask(s, k, p); CHECK(x.way == bf::Borrow && !x.counts); bf::tell(s, k, x, x.way, 5); CHECK(s.reads.load() == 1); }
    {   // (the account: a program whose borrowed reads take twice as long, whatever is forecast, whatever order: never more than the allowance and one read's error beyond)
        for(int kinds = 1; kinds <= 5; kinds++){ bf::State s; double lost = 0, zero = 0, most = 0; for(int i = 0; i < 3000; i++){ bf::Question p = q; bf::Batch o = *q.own.batches, l = *q.lent.batches; const double by = 1 + (i*7 % kinds); o.times = (int)(o.times*by); l.times = (int)(l.times*by); p.own.batches = &o; p.lent.batches = &l;
                const bf::Answer x = bf::ask(s, k, p); const double t0 = x.rawZeroMs, tb = 2*t0; bf::tell(s, k, x, x.way, x.way ? tb : t0); if(x.way){ lost += tb - t0; if(tb - t0 > most) most = tb - t0; } zero += t0; }
            CHECK(lost <= (0.02*zero > 20 ? 0.02*zero : 20) + most + 1e-6 && lost > 0); } }
    {   // (a disturbed read or two as with 0 do not decide: borrowing takes 1.3 times as long, two times of 0 are three times too long)
        bf::State s; double lost = 0, zero = 0; for(int i = 0; i < 60; i++){ const bf::Answer x = bf::ask(s, k, q); const double t0 = x.rawZeroMs; bf::tell(s, k, x, x.way, x.way ? 1.3*t0 : i < 3 ? 3*t0 : t0); if(x.way) lost += 0.3*t0; zero += t0; } CHECK(lost < 0.1*zero); }
    {   // Question::given: a codec with a forecast of the caller's own. No Work, no prices
        const bf::Constants none; bf::Batch o, l; o.stored = 2e7; o.decoded = 3.2e7; o.frames = o.units = 64; o.times = 8; l = o; l.stored *= 4; l.decoded *= 4; l.frames = l.units = 256; l.times = 2;
        bf::Question g; g.cpus = 4; g.own.batches = &o; g.own.count = 1; g.lent.batches = &l; g.lent.count = 1;
        { bf::State s; CHECK(!std::strcmp(bf::ask(s, none, g).why, "no constants")); CHECK(!std::strcmp(bf::ask(s, bf::constantsFor(8, 1.41, false), g).why, "content not known")); }
        g.given.zeroMs = 100; g.given.zeroHostMs = 10; g.given.lentMs = 40; g.given.lentHostMs = 20; g.given.content = 5; g.given.measured = true; g.again = 1; g.before = 3;
        {   // (the figures as handed in: nothing added but before and again, twice for the borrowed one)
            bf::State s; const bf::Answer a = bf::ask(s, none, g); CHECK(a.way == bf::Borrow && a.learns && a.counts && a.rawZeroMs == 104 && a.rawLentMs == 45 && a.zeroMs == 104 && a.lentMs == 45 && a.hostZeroMs == 10 && a.hostLentMs == 20 && a.sort == 5*4 + 2);
            bf::Question x = g; const bf::Constants k5 = bf::constantsFor(7, 1.335, false); x.work = &w; x.afterBytes = 1e9; x.cpus = 77; const bf::Answer b = bf::ask(s, k5, x); CHECK(b.rawZeroMs == a.rawZeroMs && b.rawLentMs == a.rawLentMs && b.sort == a.sort && b.sameZero == a.sameZero && b.sameLent == a.sameLent && b.way == a.way);
            x = g; x.busyMs = 50; const bf::Answer c = bf::ask(s, none, x); CHECK(std::fabs(c.zeroMs - bf::besideMs(104, 14, 50)) < 1e-9 && std::fabs(c.lentMs - bf::besideMs(45, 25, 50)) < 1e-9);
            x = g; x.lent = bf::Plan(); x.given.lentMs = 0; const bf::Answer d = bf::ask(s, none, x); CHECK(d.way == bf::AsWithZero && d.rawZeroMs == a.rawZeroMs && !std::strcmp(d.why, "no way through the block"));
            x = g; x.lent.inFlight = 9; CHECK(bf::ask(s, none, x).rawZeroMs == a.rawZeroMs);
            x = g; x.given.lentMs = 0; const bf::Answer e = bf::ask(s, none, x); CHECK(e.way == bf::AsWithZero && !e.learns && e.rawZeroMs == a.rawZeroMs && e.rawLentMs == 0 && !std::strcmp(e.why, "no forecast"));
        }
        {   // (the first read: only where the figures were fitted on this card, whatever Constants::measured says, and by more than the library's margin)
            for(int cpu = 0; cpu < 2; cpu++) for(int mine = 0; mine < 2; mine++) for(int theirs = 0; theirs < 2; theirs++) for(double t : {10., 30., 40., 60., 90.}){
                bf::Constants c; c.measured = theirs != 0; bf::State s; bf::Question x = g; x.again = x.before = 0; x.zeroOnCpu = cpu != 0; x.given.zeroHostMs = 90; x.given.measured = mine != 0; x.given.lentMs = t; x.given.lentHostMs = 0; const bf::Answer a = bf::ask(s, c, x);
                CHECK((a.way == bf::Borrow) == (mine && 100 > (cpu ? c.firstMargin : c.firstMarginGpu)*t)); if(a.way != bf::Borrow) CHECK(!std::strcmp(a.why, "the first read")); }
        }
        {   // (figures that are none: as with 0, nothing learnt; a read that fails otherwise borrows all the same)
            for(int m = 0; m < 5; m++) for(double v : {nan, inf, -inf, -1., 1e9, 1e300, 16.}){
                bf::Question x = g; if(m == 4){ if(v == v && v <= 16 && v >= -1) x.given.content = (int)v; else continue; } else (m == 0 ? x.given.zeroMs : m == 1 ? x.given.zeroHostMs : m == 2 ? x.given.lentMs : x.given.lentHostMs) = v == 16. ? (m % 2 ? 100.5 : 9.) : v;
                bf::State s; bf::Answer a = bf::ask(s, none, x); CHECK(a.way == bf::AsWithZero && !a.learns && a.counts && a.zeroMs == a.zeroMs && a.lentMs == a.lentMs && a.rawZeroMs == (m == 2 || m == 3 ? 104 : 0)); bf::tell(s, none, a, a.way, 50); CHECK(s.reads.load() == 1 && s.spentUs.load() == 50000); for(auto &i : s.learnt) for(auto &j : i) if(j.load()) bad++;
                x.zeroFails = true; CHECK(bf::ask(s, none, x).way == bf::Borrow); }
            bf::State s; bf::Question x = g; x.given.zeroMs = 0; CHECK(!std::strcmp(bf::ask(s, none, x).why, "question not understood"));
            x = g; x.zeroOnCpu = true; x.given.zeroHostMs = 0; CHECK(bf::ask(s, none, x).learns); x.busyMs = 5; CHECK(!std::strcmp(bf::ask(s, none, x).why, "question not understood")); x.busyMs = -1; CHECK(!std::strcmp(bf::ask(s, none, x).why, "question not understood")); x.given.zeroHostMs = 90; CHECK(bf::ask(s, none, x).learns);
        }
        {   // (what one content taught is not taken for another's own; the same read is known again by its stored share, too)
            bf::State s; bf::Question x = g; const bf::Answer a = bf::ask(s, none, x); x.given.content = 6; const bf::Answer b = bf::ask(s, none, x); CHECK(a.sort >> 2 == 5 && b.sort >> 2 == 6); l.stored *= 0.5; x = g; const bf::Answer c = bf::ask(s, none, x); l.stored *= 2; CHECK(c.sort == a.sort && !bf::inside::alike(c.sameLent, a.sameLent) && bf::inside::alike(a.sameLent, bf::ask(s, none, g).sameLent)); }
        for(int cpu = 0; cpu < 2; cpu++) for(int mine = 0; mine < 2; mine++) for(double told : {0.4, 0.7, 1., 1.5, 3.}) for(double block : {30., 80., 95., 130., 250.}){
            // (a forecast that misses 0 by up to 2.5 times, either way, in loops of 100: it settles on the faster way, and where that is 0 the loss stays within the promise and one read)
            bf::State s; bf::Question x = g; x.again = x.before = 0; x.zeroOnCpu = cpu != 0; x.given.zeroMs = 100*told; x.given.zeroHostMs = 90*told; x.given.lentMs = 60; x.given.measured = mine != 0; double t = 0; int late = 0;
            for(int i = 0; i < 100; i++){ const bf::Answer a = bf::ask(s, none, x); const double ms = a.way ? block : 100; bf::tell(s, none, a, a.way, ms); t += ms; if(i >= 50) late += a.way; }
            CHECK(t <= 1e4 + none.allowMs + none.budget*1e4 + more1(0, block - 100)); if(block < 90 && told >= 1) CHECK(late >= 40); if(block > 110) CHECK(late <= 3); }
    }
    {   // ==== What a review of version 5 found, each as a test. Figures handed in by Question::given, so that no constant decides
        bf::Constants m; m.batch = 1; bf::Batch o, l; o.stored = 2e7; o.decoded = 3.2e7; o.frames = o.units = 64; o.times = 8; l = o; l.stored *= 8; l.decoded *= 8; l.frames = l.units = 512; l.times = 1;
        const auto read = [&](const double zeroMs, const double lentMs, const int content, const bool cpu){ bf::Question g; g.cpus = 4; g.own.batches = &o; g.own.count = 1; g.lent.batches = &l; g.lent.count = 1; g.zeroOnCpu = cpu;
            g.given.zeroMs = zeroMs; g.given.zeroHostMs = cpu ? 0.9*zeroMs : 0.2*zeroMs; g.given.lentMs = lentMs; g.given.lentHostMs = 0.3*lentMs; g.given.content = content; g.given.measured = true; return g; };
        for(int cpu = 0; cpu < 2; cpu++){
            {   // (a first borrowed read of a small content disturbed, 5 times as long; then another content, 2.65 times as fast by the block: it borrows after a few reads)
                bf::State s; const bf::Question x = read(12, 4, 1, cpu != 0), c = read(57.6, 21.7, 2, cpu != 0); bf::Answer a = bf::ask(s, m, x); for(int i = 0; i < 4 && !a.way; i++){ bf::tell(s, m, a, a.way, 12); a = bf::ask(s, m, x); } CHECK(a.way == bf::Borrow); bf::tell(s, m, a, bf::Borrow, 20);
                int n = 0; for(int i = 0; i < 1000; i++){ a = bf::ask(s, m, c); n += a.way; bf::tell(s, m, a, a.way, a.way ? 21.7 : 57.6); } CHECK(n > 900); }
            {   // (a borrowed read that stood still for 10 minutes: counted as 3 times 0's time at most, and borrowed again within 200 reads; so with a read as with 0, which gives no budget either; a look counts a second at most)
                bf::State s; const bf::Question x = read(90, 28, 1, cpu != 0); bf::Answer a; for(int i = 0; i < 20; i++){ a = bf::ask(s, m, x); bf::tell(s, m, a, a.way, a.way ? 28 : 90); } bf::tell(s, m, bf::ask(s, m, x), bf::Borrow, 6e5); CHECK(s.lostUs.load() > 0 && (double)s.lostUs.load() < 3.1*90e3);
                int i = 0; for(; i < 1000; i++){ a = bf::ask(s, m, x); if(a.way) break; bf::tell(s, m, a, a.way, 90); } CHECK(i < 200); const double was = (double)s.spentUs.load(); bf::tell(s, m, bf::ask(s, m, x), bf::AsWithZero, 6e5); CHECK((double)s.spentUs.load() - was < 3.1*90e3); const uint64_t lost = s.lostUs.load(); bf::foundNothing(s, 6e5); CHECK(s.lostUs.load() - lost < 1000100); }
            for(double share : {0.3, 0.8}) for(double busy : {5., 40., 400.}){   // (beside work that hides what the block takes, or both: the borrowed reads count, so comparisons go on; 0's time falls to half of it: it is seen, also where its own time is hidden)
                bf::State s; bf::Question x = read(60, 35, 1, cpu != 0); x.given.lentHostMs = 35*share; double t = 0, z = 0; int since = 0, longest = 0; for(int i = 0; i < 400; i++){ const double B = i < 3 ? 0 : busy, now = i < 60 ? 1 : 0.5; x.busyMs = B; const bf::Answer a = bf::ask(s, m, x);
                    const double t0 = bf::besideMs(now*60, now*x.given.zeroHostMs, B), tb = bf::besideMs(35, x.given.lentHostMs, B), ms = a.way ? tb : t0; bf::tell(s, m, a, a.way, ms, bf::Busy(B)); since = a.way ? since + 1 : 0; if(since > longest) longest = since; if(i >= 100){ t += ms; z += t0; } } CHECK(longest <= 32 && t <= 1.01*z); }
            {   // (what a hidden read leaves: a count, for the same read and for its sort, and the most its time can be)
                bf::State s; bf::Question x = read(60, 35, 1, cpu != 0); x.given.lentHostMs = 28; for(int i = 0; i < 8; i++){ const bf::Answer a = bf::ask(s, m, x); bf::tell(s, m, a, i % 2 ? bf::Borrow : bf::AsWithZero, i % 2 ? 50 : 60); } const int way = cpu ? 0 : 1; x.busyMs = 40; const bf::Answer a = bf::ask(s, m, x); const auto b = bf::inside::load(s, a.sort, 2); bf::inside::Seen mine, mate; CHECK(bf::inside::find(s, a.sort, 2, a.sameLent, mine) >= 0 && bf::inside::find(s, a.sort, way, a.sameZero, mate) >= 0);
                bf::tell(s, m, a, bf::Borrow, 45, bf::Busy(40)); const auto c = bf::inside::load(s, a.sort, 2); bf::inside::Seen mine2, mate2; bf::inside::find(s, a.sort, 2, a.sameLent, mine2); bf::inside::find(s, a.sort, way, a.sameZero, mate2);
                CHECK(c.count == b.count + 1 && c.n == b.n && c.off < b.off && std::fabs(c.off - std::log(45/35.)) < 0.003 && mine2.since == mine.since + 1 && mate2.since == mate.since + 1 && mine2.n == mine.n && std::fabs(mine2.off - std::log(45/35.)) < 0.003 && std::fabs(mate2.off - mate.off) < 1e-9); }
            {   // (nothing is learnt of a read whose busyMs is a little above what was waited: another clock)
                bf::State s; const bf::Question x = read(60, 25, 1, cpu != 0); bf::Answer a; for(int i = 0; i < 12; i++){ a = bf::ask(s, m, x); bf::tell(s, m, a, a.way, a.way ? 25 : 60); } a = bf::ask(s, m, x); const double was = a.lentMs; bf::tell(s, m, a, bf::Borrow, 65, bf::Busy(67)); CHECK(std::fabs(bf::ask(s, m, x).lentMs - was) < 1e-9); }
            {   // (the first read beside work not timed before is known again)
                bf::State s; bf::Question x = read(60, 25, 1, cpu != 0); x.busyMs = -1; const bf::Answer a = bf::ask(s, m, x); CHECK(a.way == bf::AsWithZero && a.sameZero && a.sameLent); bf::tell(s, m, a, a.way, bf::besideMs(72, 1.2*x.given.zeroHostMs, 10), bf::Busy(10)); x.busyMs = 0; CHECK(std::fabs(bf::ask(s, m, x).zeroMs - 72) < 1); }
        }
        {   // (a content never borrowed, 0 by the CPU, told 10 % faster only: not tried however many reads as with 0; told 25 % faster but held back by what others of its kind showed: tried after 8)
            bf::State s; for(int i = 0; i < 200; i++){ const bf::Answer a = bf::ask(s, m, read(60, 54, 1, true)); CHECK(a.way == bf::AsWithZero); bf::tell(s, m, a, a.way, 60); } }
        {   // (0 by the CPU takes 7 times as long as forecast, nothing measured through the block: it may be as far off. Told dearer it is not tried in 12 reads, told 2.5 times as fast it is within 6. Another
            // content, of which nothing was measured, may borrow at once: known from others only, 0's excess is not held against the block)
            const auto play = [&](bf::State &s, const bf::Question &x, const double zeroMs, const double lentMs, const int n){ int first = 0; for(int i = 1; i <= n; i++){ const bf::Answer a = bf::ask(s, m, x); if(a.way && !first) first = i; bf::tell(s, m, a, a.way, a.way ? lentMs : zeroMs); } return first; };
            bf::State s, r, u, v, w1; CHECK(play(s, read(100, 150, 1, true), 700, 1050, 12) == 0); bf::State o1; play(o1, read(100, 150, 1, true), 700, 1050, 1); CHECK(bf::ask(o1, m, read(120, 40, 2, true)).way == bf::Borrow);
            const int first = play(r, read(100, 40, 1, true), 700, 280, 12); CHECK(first > 2 && first <= 6);
            // (0 as long as told or a little shorter: nothing changes, the second read borrows)
            CHECK(play(u, read(100, 50, 1, true), 100, 50, 4) == 2); CHECK(play(v, read(100, 50, 1, true), 95, 50, 4) == 2);
            // (both ways the GPU's: the block's forecast follows 0's already, and is not taken to be further off than that)
            const int gpu = play(w1, read(100, 70, 1, false), 300, 210, 8); CHECK(gpu > 1);
            // (another read of the sort, 0 known from the first: the same)
            CHECK(!std::strcmp(bf::ask(s, m, read(110, 60, 1, true)).why, "not sure enough yet"));
        }
        {   // (a first borrowed read stands still, 6000 times as long, once: tell counts 3 times 0's time, and so does the price of trying again. Not before 2 % of the reading covers both, and not much later)
            bf::State s; const bf::Question x = read(100, 40, 1, false); bf::Answer a = bf::ask(s, m, x); CHECK(a.way == bf::Borrow); bf::tell(s, m, a, a.way, 6000*40.); int next = 0, n = 0;
            for(int i = 2; i <= 4000; i++){ a = bf::ask(s, m, x); if(a.way){ n++; if(!next) next = i; } bf::tell(s, m, a, a.way, a.way ? 40 : 100); } CHECK(next >= 250 && next <= 330); CHECK(n > 3400);
        }
        {   // (so small a forecast of the caller's that nothing is left of it beside what was told: none, and nothing learnt)
            for(const double v : {1e-300, 1e-17}) for(int w = 0; w < 2; w++){ bf::State s; bf::Question x = read(100, 40, 1, false); x.before = 0.5; (w ? x.given.lentMs : x.given.zeroMs) = v; (w ? x.given.lentHostMs : x.given.zeroHostMs) = 0; const bf::Answer a = bf::ask(s, m, x); CHECK(a.way == bf::AsWithZero && !a.learns && a.counts && !std::strcmp(a.why, "no forecast")); }
            // (the two values for reads whose 0 was measured twice are zstd's: a forecast of the caller's own keeps its unsure and hopeCpu)
            bf::Constants c = m, d = m; c.unsureOnce = 0.30; c.hopeCpuOnce = -0.10; c.unsure = d.unsure = 0.7; c.allowMs = d.allowMs = 10; c.budget = d.budget = 0; bf::State s, t;
            for(int i = 0; i < 8; i++){ const bf::Question x = read(100, 60, 1, true); const bf::Answer a = bf::ask(s, c, x), b = bf::ask(t, d, x); CHECK(a.way == b.way && a.way == bf::AsWithZero); bf::tell(s, c, a, a.way, 100); bf::tell(t, d, b, b.way, 100); }
        }
        {   // (two contents with nearly the same forecast: the one's reads as with 0 do not put off the other's comparison for ever)
            bf::Constants k9 = m; bf::State s; const bf::Question p1 = read(101, 85, 1, false), p2 = read(97, 95, 1, false); std::vector<char> ways; for(int i = 0; i < 3000; i++){ const bool second = i % 2 != 0; const bf::Answer a = bf::ask(s, k9, second ? p2 : p1);
                const double t0 = second ? 119 : 101, ms = a.way ? (second ? 125 : 105) : t0; bf::tell(s, k9, a, a.way, ms); if(!second) ways.push_back((char)a.way); } int since = 0, longest = 0; for(char c : ways){ since = c ? since + 1 : 0; if(since > longest) longest = since; } CHECK(longest <= 32); }
        {   // (the most a block could win, also beside work of the program, 0 by the CPU: never less than a content's forecast wins)
            const bf::Constants k9 = bf::constantsFor(8, 1.41, false); unsigned r = 7; const auto next = [&](const double from, const double to){ r = r*1103515245u + 12345u; return from + (to - from)*((r >> 8) % 10001)/1e4; }; int under = 0;
            for(int i = 0; i < 20000; i++){ bf::Work y; const double frame = 65536*(1 + (int)next(0, 8)), stored = next(0.05, 0.9)*frame; y.frames = 1; y.decoded = y.mostDecoded = (uint64_t)frame; y.stored = (uint64_t)stored; y.literals = y.mostLiterals = (uint64_t)(next(0, 1)*(8*stored < frame ? 8*stored : frame)); if(y.mostLiterals > 131072) y.mostLiterals = 131072;
                y.sequences = y.mostSequences = (uint64_t)(next(0, 0.12)*frame); bf::Batch b1, b2; const double n = 8*(1 + (int)next(0, 100)); b1.frames = n; b1.decoded = n*frame; b1.stored = n*stored; b1.times = 8; b2 = b1; b2.frames *= 8; b2.decoded *= 8; b2.stored *= 8; b2.times = 1;
                bf::Question x; x.work = &y; x.cpus = 1 + (int)next(0, 16); x.zeroOnCpu = i % 2 != 0; x.own.batches = &b1; x.own.count = 1; x.lent.batches = &b2; x.lent.count = 1; x.busyMs = i % 4 < 2 ? 0 : next(0, 300); const bf::State none; const bf::Answer a = bf::ask(none, k9, x); if(a.zeroMs - a.lentMs > bf::mostGainMs(k9, 8*b1.stored, 8*b1.decoded, 8*b1.frames, x.cpus, x.zeroOnCpu, x.own, x.lent)) under++; }
            CHECK(under == 0); }
        {   // (fixed times for tests: only above 0 and finite; a Work without its biggest frame)
            bf::State s; for(double v : {nan, inf, -1., 0., 1e300}){ s.fixTimes(5, 5); s.fixTimes(v, v); CHECK(s.fixedUs[0].load() == -1 && s.fixedUs[1].load() == -1); } bf::Work y = w; y.mostDecoded = 0; y.mostSequences = 10; const bf::Batch b1 = o; CHECK(std::isfinite(bf::inside::batchMs(bf::constantsFor(8, 1.41, false), y, b1, 0))); }
    }
    {   // ==== How far the CPU has decoded when it first has to wait for the program's work (Question::cpuAheadBytes)
        const bf::Constants c = bf::constantsFor(8, 1.41, false); const double none = -1; const bf::State fresh;
        bf::Work y; y.known = true; y.frames = 8; y.decoded = 8*131072; y.stored = 700000; y.literals = 500000; y.sequences = 20000; y.copied = 1000; y.mostDecoded = 131072; y.mostLiterals = 70000; y.mostSequences = 3000;
        // (parts of the CPU's way one after another by a clock: so many in flight, the first upload not before the program's work ends)
        const auto clock = [](const int n, const double d, const double u, const int flight, const double work){ std::vector<double> dec, up; for(int i = 0; i < n; i++){ const double from = more1(i ? dec[(size_t)i - 1] : 0, i >= flight ? up[(size_t)(i - flight)] : 0); dec.push_back(from + d); up.push_back(more1(more1(dec.back(), i ? up.back() : 0), work) + u); } return up.back(); };
        for(const double MB : {20., 67., 113.246208, 300., 1000.}) for(int cpus = 1; cpus <= 16; cpus *= 4){
            const double dec = MB*1e6, fr = dec/131072; double two = 0, same = 0, one = 0, zero = 0, all = 0, lots = 0; const double ms = bf::cpuMs(c, y, dec, fr, cpus, 0, &two), parts = more1(1, std::ceil(dec/(c.cpuPartMB*1e6) - 0.2)), u = dec/(c.uploadGBs*1e6)/parts, d = (ms - u)/parts > u ? (ms - u)/parts : ms - parts*u;     // (a part decoded; the slower of the two sets the pace)
            // (the time on an empty stream is the same whatever is told; not told: two parts; as told: so many parts)
            CHECK(ms == bf::cpuMs(c, y, dec, fr, cpus, 0, &same, none) && same == two && ms == bf::cpuMs(c, y, dec, fr, cpus, 0, &one, dec/parts) && ms == bf::cpuMs(c, y, dec, fr, cpus, 0, &zero, 0) && ms == bf::cpuMs(c, y, dec, fr, cpus, 0, &all, dec) && ms == bf::cpuMs(c, y, dec, fr, cpus, 0, &lots, inf));
            CHECK(d > 0 && zero == 0 && std::fabs(one - d) < 1e-6 && lots == all && std::fabs(ms - all - parts*u) < 1e-6 && std::fabs(two - (parts > 1 ? d + more1(0, d - u) : d)) < 1e-6);
            { double v = 0; bf::cpuMs(c, y, dec, fr, cpus, 0, &v, 2*dec/parts); CHECK(std::fabs(v - two) < 1e-6); bf::cpuMs(c, y, dec, fr, cpus, 0, &v, 0.5*dec/parts); CHECK(std::fabs(v - 0.5*d) < 1e-6); }
            double last = -1; for(int i = 0; i <= 40; i++){ double v = 0; bf::cpuMs(c, y, dec, fr, cpus, 0, &v, 0.03*i*dec); CHECK(v >= last && v <= ms); last = v; }
            // (beside work longer than the read, by the clock: one, two in flight; more: at most an upload a part too long. With one in flight the clock's own time on an empty stream is longer, by the uploads that nothing is decoded beside: what is done before is the same)
            const int n = (int)parts; const double work = 3*ms; for(int flight = 1; flight <= n && flight <= 5; flight++){ double v = 0; bf::cpuMs(c, y, dec, fr, cpus, 0, &v, flight*dec/parts); const double real = work + clock(n, d, u, flight, 0) - clock(n, d, u, flight, work); CHECK(v <= real + 1e-6 && v >= real - (flight > 2 ? (flight - 2)*u : 0) - 1e-6); } }
        // (cpp-zarr's case: 384 x 384 x 384 of 16 bits, 94 ms alone, 145 to 194 ms beside 100 ms of work with one part in flight. Not told: a little over 100)
        bf::Batch b; b.decoded = 384.*384*384*2; b.stored = 0.65*b.decoded; b.frames = 864; bf::Question x; x.work = &y; x.cpus = 4; x.zeroOnCpu = true; x.lent.batches = &b; x.lent.count = 1; x.busyMs = 100;
        const bf::Constants z = cpuTakes(c, x, 94); const auto beside = [&](const double ahead){ bf::Question q8 = x; q8.cpuAheadBytes = ahead; return bf::ask(fresh, z, q8).zeroMs; };
        CHECK(std::fabs(bf::ask(fresh, z, x).rawZeroMs - 94) < 0.01 && beside(none) > 100 && beside(none) < 125 && beside(none) == bf::ask(fresh, z, x).zeroMs);
        CHECK(beside(0.5*b.decoded) > 140 && beside(0.5*b.decoded) < 160 && beside(32 << 20) > 160 && beside(32 << 20) < 175 && beside(16 << 20) > beside(32 << 20) && beside(16 << 20) < 194 && std::fabs(beside(0) - 194) < 0.01 && beside(b.decoded) < beside(0.5*b.decoded) - 30);
        {   // (so where the block is told 130 ms beside that work, it is the faster of the two for a reader with one part in flight, and not for one with two)
            bf::Constants v = z; v.measured = true; v.firstMargin = 1; v.unsure = 0; double lo = 0, hi = 1e3; bf::Constants r = v; for(int i = 0; i < 100; i++){ r = v; r.batch = 0.5*(lo + hi); (bf::ask(fresh, r, x).lentMs < 130 ? lo : hi) = r.batch; }
            bf::Question q8 = x; const bf::Answer a = bf::ask(fresh, r, q8); q8.cpuAheadBytes = 32 << 20; const bf::Answer o = bf::ask(fresh, r, q8); CHECK(std::fabs(a.lentMs - 130) < 0.1 && a.lentMs == o.lentMs && a.zeroMs < a.lentMs && o.zeroMs > o.lentMs && a.rawZeroMs == o.rawZeroMs && a.sameZero == o.sameZero && a.sort == o.sort); }
        const auto alike = [](const bf::Answer &a, const bf::Answer &o){ return a.way == o.way && a.zeroMs == o.zeroMs && a.lentMs == o.lentMs && a.rawZeroMs == o.rawZeroMs && a.rawLentMs == o.rawLentMs && a.lowZeroMs == o.lowZeroMs && a.busyMs == o.busyMs && a.hostLentMs == o.hostLentMs && a.times == o.times && a.lowTimes == o.lowTimes && a.leastShare == o.leastShare && a.sameZero == o.sameZero && a.sameLent == o.sameLent && a.learns == o.learns && a.counts == o.counts && !std::strcmp(a.why, o.why); };
        // (nothing of the program's under way: the same answers and the same account over a whole program, whatever is told, also after reads that saw some; and where it is not looked at, beside work too: 0 on the GPU, a forecast given)
        for(const double ahead : {0., 1e6, 56e6, 1e12, inf}) for(int how = 0; how < 3; how++){
            bf::State s, t; bf::Constants v = z; v.measured = true; int borrowed = 0; bf::Batch own = b; own.decoded /= 8; own.stored /= 8; own.frames /= 8; own.times = 8;
            for(int i = 0; i < 200; i++){ bf::Question p = x; p.busyMs = how ? (i % 3 ? 30 : -1) : 0; if(how == 1){ p.zeroOnCpu = false; p.own.batches = &own; p.own.count = 1; } if(how == 2){ p.given.zeroMs = 94; p.given.zeroHostMs = 40; p.given.lentMs = 60; p.given.lentHostMs = 20; p.given.measured = true; }
                bf::Question o = p; o.cpuAheadBytes = ahead; const bf::Answer a = bf::ask(s, v, p), g = bf::ask(t, v, o); CHECK(alike(a, g) && (!how || a.hostZeroMs == g.hostZeroMs)); borrowed += a.way; const double took = (a.way ? 60 : 94) + 0.1*(i % 7) + (how ? 30 : 0); bf::tell(s, v, a, a.way, took, bf::Busy(how ? 30 : 0)); bf::tell(t, v, g, g.way, took, bf::Busy(how ? 30 : 0)); }
            CHECK(borrowed > 0 && s.lostUs.load() == t.lostUs.load() && s.spentUs.load() == t.spentUs.load() && s.reads.load() == t.reads.load()); }
        // (work that the program had going before does not come back into a read on an empty stream)
        { bf::State s; bf::Question p = x; p.busyMs = -1; const bf::Answer a = bf::ask(s, z, p); bf::tell(s, z, a, a.way, 200, bf::Busy(100)); p.busyMs = 0; p.cpuAheadBytes = 32 << 20; CHECK(bf::ask(s, z, p).busyMs == 0); }
        // (what is learnt beside work is the way's own time, where one part is in flight and that is told: what a program without work learns)
        { bf::State s, t; for(int i = 0; i < 6; i++){ bf::Question p = x; p.busyMs = -1; p.cpuAheadBytes = 32 << 20; const bf::Answer a = bf::ask(s, z, p); bf::Question q0 = x; q0.busyMs = 0; const bf::Answer o = bf::ask(t, z, q0); const double before = 1.25*94*(32 << 20)/b.decoded*0.95; bf::tell(s, z, a, bf::AsWithZero, 100 + 1.25*94 - before, bf::Busy(100)); bf::tell(t, z, o, bf::AsWithZero, 1.25*94); }
          bf::Question q0 = x; q0.busyMs = 0; CHECK(std::fabs(bf::ask(s, z, q0).zeroMs/bf::ask(t, z, q0).zeroMs - 1) < 0.03); }
        // (no number: not understood, where it is looked at)
        { bf::Question p = x; p.cpuAheadBytes = nan; bf::Answer a = bf::ask(fresh, z, p); CHECK(a.way == bf::AsWithZero && !std::strcmp(a.why, "question not understood")); p.zeroOnCpu = false; p.own = p.lent; a = bf::ask(fresh, z, p); CHECK(a.rawZeroMs > 0 && a.learns); }
        {   // (the most a block could win beside work: never less than a content's forecast wins, however little the CPU decodes before, though it is not told of that)
            unsigned r = 11; const auto next = [&](const double from, const double to){ r = r*1103515245u + 12345u; return from + (to - from)*((r >> 8) % 10001)/1e4; }; int under = 0;
            for(int i = 0; i < 20000; i++){ bf::Work v; const double frame = 65536*(1 + (int)next(0, 8)), stored = next(0.05, 0.9)*frame; v.known = true; v.frames = 1; v.decoded = v.mostDecoded = (uint64_t)frame; v.stored = (uint64_t)stored; v.literals = v.mostLiterals = (uint64_t)(next(0, 1)*(8*stored < frame ? 8*stored : frame));
                v.sequences = v.mostSequences = (uint64_t)(next(0, 0.12)*frame); bf::Batch b2; b2.frames = 64*(1 + (int)next(0, 100)); b2.decoded = b2.frames*frame; b2.stored = b2.frames*stored; bf::Question p; p.work = &v; p.cpus = 1 + (int)next(0, 16); p.zeroOnCpu = true; p.lent.batches = &b2; p.lent.count = 1; p.busyMs = next(0, 600); p.cpuAheadBytes = next(0, 1.2)*b2.decoded;
                const bf::Answer a = bf::ask(fresh, c, p); const double gain = a.zeroMs - a.lentMs; under += gain > 1e-6 + bf::mostGainMs(c, b2.stored, b2.decoded, b2.frames, p.cpus, true, p.own, p.lent); }
            CHECK(under == 0); }
    }
    {   // compared: a comparison that was made counts as made, told or not
        const bf::Constants c = bf::constantsFor(8, 1.41, false); bf::Batch b; b.decoded = 64e6; b.stored = 32e6; b.frames = 64;
        const auto asks = [&](const bf::State &s, const bool cpu, const double lent, const double zero){ bf::Question p; p.own.batches = &b; p.own.count = 1; p.lent = p.own; p.zeroOnCpu = cpu; p.cpus = 8; p.given.zeroMs = zero; p.given.zeroHostMs = 1; p.given.lentMs = lent; p.given.content = 3; p.given.measured = true;
            const bf::Answer x = bf::ask(s, c, p); CHECK(x.due == !std::strcmp(x.why, "to compare with")); CHECK(!x.due || x.way == bf::AsWithZero); return x; };
        // (borrows until a comparison is due, and says after how many)
        const auto untilDue = [&](bf::State &s, const bool cpu){ int n = 0; for(; n < 500; n++){ const bf::Answer x = asks(s, cpu, 10, 100); if(x.due) break; CHECK(x.way == bf::Borrow); bf::tell(s, c, x, bf::Borrow, 10); } return n; };
        const auto words = [](const bf::State &s, const bool spent, const bool waits){ std::vector<uint64_t> v; for(const auto &x : s.learnt) for(const auto &y : x) v.push_back(y.load()); for(const auto &x : s.seen) v.push_back(x.load()); for(const auto &x : s.untold) for(const auto &y : x) v.push_back(y.load()); if(waits) for(const auto &x : s.waits) for(const auto &y : x) v.push_back(y.load());
            v.push_back(s.lostUs.load()); v.push_back(s.reads.load()); v.push_back(s.busy.load()); if(spent) v.push_back(s.spentUs.load()); return v; };
        for(const bool cpu : {false, true}){
            // (not called, it stays due; called with a time that says nothing new, the next ones come after 4, 8, 16, 32, 32 ... borrowed reads: 0 was never measured)
            { bf::State s; CHECK(untilDue(s, cpu) == 4); for(int i = 0; i < 50; i++) CHECK(asks(s, cpu, 10, 100).due);
              for(const int n : {8, 16, 32, 32, 32, 32, 32}){ const bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 300, false); CHECK(untilDue(s, cpu) == n); }
              // (one that is told: from there on as version 8)
              const bf::Answer x = asks(s, cpu, 10, 100); bf::State o; for(int i = 0; i < 4; i++) bf::tell(o, c, asks(o, cpu, 10, 100), bf::Borrow, 10); bf::compared(s, &x, 1, -1, false); bf::tell(s, c, x, bf::AsWithZero, 100); bf::tell(o, c, asks(o, cpu, 10, 100), bf::AsWithZero, 100);
              CHECK(untilDue(s, cpu) == untilDue(o, cpu)); }
            // (0 measured once: 6 borrowed reads, then 12, 24, and 32 for good)
            { bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); CHECK(untilDue(s, cpu) == 6); for(const int n : {12, 24, 32, 32, 32}){ const bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 300, false); CHECK(untilDue(s, cpu) == n); } }
            // (never measured, and less was waited: believed of this very read, whatever others of its sort take afterwards)
            { bf::State s; untilDue(s, cpu); const bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 40, false); for(int i = 0; i < 6; i++){ const bf::Answer o = asks(s, cpu, 20, 200); CHECK(o.sort == x.sort && o.sameZero != x.sameZero); bf::tell(s, c, o, bf::AsWithZero, 200); }
              CHECK(std::fabs(asks(s, cpu, 10, 100).zeroMs - 40) < 0.5); }
            // (a time: less than 0 is believed to take is believed, more is not, measured before or not)
            for(const bool measured : {false, true}){ bf::State s; if(measured) bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); untilDue(s, cpu); bf::Answer x = asks(s, cpu, 10, 100); CHECK(std::fabs(x.zeroMs - 100) < 1);
              bf::compared(s, &x, 1, 300, false); untilDue(s, cpu); x = asks(s, cpu, 10, 100); CHECK(std::fabs(x.zeroMs - 100) < 1);
              bf::compared(s, &x, 1, 40, false); x = asks(s, cpu, 10, 100); CHECK(std::fabs(x.zeroMs - 40) < 0.4 && x.way == bf::Borrow); untilDue(s, cpu); x = asks(s, cpu, 10, 100);
              bf::compared(s, &x, 1, 9, false); x = asks(s, cpu, 10, 100); CHECK(std::fabs(x.zeroMs - 9) < 0.1 && x.way == bf::AsWithZero && !x.due); }
            // (disturbed: again at the next read until eight have waited, then once, then no more; its time counts all the same)
            { bf::State s; untilDue(s, cpu); for(const int times : {9, 2, 1, 1, 1, 1, 1}){ int n = 0; for(; n < 100; n++){ const bf::Answer x = asks(s, cpu, 10, 100); if(!x.due) break; bf::compared(s, &x, 1, 150, true); } CHECK(n == times); untilDue(s, cpu); }
              const bf::Answer x = asks(s, cpu, 10, 100); bf::tell(s, c, x, bf::AsWithZero, 100); untilDue(s, cpu); bf::Answer y = asks(s, cpu, 10, 100); bf::compared(s, &y, 1, 50, true); y = asks(s, cpu, 10, 100); CHECK(y.due && std::fabs(y.zeroMs - 50) < 0.5); }
            // (without any time, as failed: due until one has a time, told or not, disturbed or not)
            const int most = bf::inside::compareBlind;
            for(const int how : {0, 1, 2, 3}){ bf::State s; untilDue(s, cpu); for(int i = 1; i <= most; i++){ const bf::Answer x = asks(s, cpu, 10, 100); CHECK(x.due); bf::compared(s, &x, 1, -1, i % 2 == 0); if(i < most) CHECK(untilDue(s, cpu) == (i < 3 ? 4 << i : 32)); }
              for(int i = 0; i < 80; i++){ const bf::Answer x = asks(s, cpu, 10, 100); CHECK(x.due && x.way == bf::AsWithZero); if(i % 2) bf::compared(s, &x, 1, -1, false); }
              const bf::Answer x = asks(s, cpu, 10, 100); if(how < 2) bf::compared(s, &x, 1, 300, how == 1); else{ if(how == 2) bf::compared(s, &x, 1, -1, false); bf::tell(s, c, x, bf::AsWithZero, 100); } int n = 0; for(; how == 1 && n < 40 && asks(s, cpu, 10, 100).due; n++){ const bf::Answer y = asks(s, cpu, 10, 100); bf::compared(s, &y, 1, 300, true); }
              CHECK(asks(s, cpu, 10, 100).way == bf::Borrow && (how != 1 || n == 8)); if(!how) CHECK(untilDue(s, cpu) == (most > 3 ? 32 : 4 << most)); }
            // (offerMs: lentMs where the block is told faster, or not borrowed; of a second try the constants' time, of a first one the least that it may take, and half of 0's at most)
            { bf::State s; bf::Answer x = asks(s, cpu, 60, 100); CHECK(x.offerMs == x.lentMs); bf::tell(s, c, x, bf::AsWithZero, 100); x = asks(s, cpu, 60, 100); CHECK(x.way == bf::Borrow && x.offerMs == x.lentMs); bf::tell(s, c, x, bf::Borrow, 103); x = asks(s, cpu, 60, 100); CHECK(x.way == bf::AsWithZero && x.offerMs == x.lentMs && x.lentMs > 100);
              for(int i = 0; i < 30; i++){ x = asks(s, cpu, 60, 100); if(x.second) break; bf::tell(s, c, x, bf::AsWithZero, 100); } CHECK(x.second && x.lentMs > 100 && std::fabs(x.offerMs - 0.5*x.zeroMs) < 1e-6); }
            { bf::State s; bf::tell(s, c, asks(s, cpu, 30, 100), bf::AsWithZero, 100); bf::tell(s, c, asks(s, cpu, 30, 100), bf::Borrow, 103); bf::Answer x; for(int i = 0; i < 30; i++){ x = asks(s, cpu, 30, 100); if(x.second) break; bf::tell(s, c, x, bf::AsWithZero, 100); } CHECK(x.second && std::fabs(x.offerMs - 30) < 1e-6); }
            { bf::State s; for(int i = 0; i < 3; i++) bf::tell(s, c, asks(s, cpu, 20.4, 20), bf::AsWithZero, 20); const bf::Answer x = asks(s, cpu, 20.4, 20); if(cpu) CHECK(x.way == bf::AsWithZero && x.offerMs == x.lentMs); else CHECK(x.way == bf::Borrow && !x.second && x.lentMs > x.zeroMs && std::fabs(x.offerMs - 0.5*x.zeroMs) < 1e-6); }
            // (blocks of three sizes: one call for all, and one step further, not three)
            { bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); const double t[] = {10, 12, 15}; bf::Answer x[3]; for(const double ms : t) for(int i = 0; i < 40; i++) bf::tell(s, c, asks(s, cpu, ms, 100), bf::Borrow, ms);
              for(int i = 0; i < 3; i++){ x[i] = asks(s, cpu, t[i], 100); CHECK(x[i].due); } bf::compared(s, x, 3, 100, false); for(const double ms : t) CHECK(asks(s, cpu, ms, 100).way == bf::Borrow); CHECK((s.untold[x[0].sort][cpu ? 0 : 1].load() & 0xFFFF) == 1 && !s.untold[x[0].sort][cpu ? 1 : 0].load()); }
            // (one of three sizes is told: the others' comparison was made too, whatever is said of a time that is not there)
            for(const bool disturbed : {false, true}){ bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); const double t[] = {10, 12, 15}; bf::Answer x[3]; for(const double ms : t) for(int i = 0; i < 40; i++) bf::tell(s, c, asks(s, cpu, ms, 100), bf::Borrow, ms);
              for(int i = 0; i < 3; i++){ x[i] = asks(s, cpu, t[i], 100); CHECK(x[i].due); } bf::compared(s, x, 3, -1, disturbed); bf::tell(s, c, x[0], bf::AsWithZero, 100); for(const double ms : t) CHECK(asks(s, cpu, ms, 100).way == bf::Borrow); }
            // (nothing due: only the time spent reading, beside what waiting takes, as far as 0 is taken to need it; none for a read without a time, or none for an answer that does not count)
            { bf::State s; const bf::Answer x = asks(s, cpu, 99.5, 100); CHECK(!x.due); const std::vector<uint64_t> was = words(s, false, false); bf::compared(s, &x, 1, 60, false); CHECK(s.spentUs.load() == 60000); bf::compared(s, &x, 1, 5000, true); CHECK(s.spentUs.load() == 160000); bf::compared(s, &x, 1, -1, false);
              bf::compared(s, &x, 1, nan, false); bf::compared(s, &x, 1, inf, true); bf::compared(s, &x, 0, 50, false); bf::compared(s, nullptr, 0, 50, false); const bf::Answer none = bf::Answer(); bf::compared(s, &none, 1, 50, false); CHECK(s.spentUs.load() == 160000 && words(s, false, false) == was); }
            // (times that are none, for one that is due: as without one, and nothing is learnt)
            for(const double ms : {nan, inf, -inf, 0.0, 1e12}){ bf::State s; untilDue(s, cpu); const bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, ms, false); const bf::Answer y = asks(s, cpu, 10, 100); CHECK((y.way == bf::Borrow) == (most > 1) && y.zeroMs == x.zeroMs); }
            // (a second try that is lent nothing: not called, asked for at every read from the 17th on; called, after 16 reads each time, itself the first of them)
            for(const bool called : {false, true}){ bf::State s; bf::tell(s, c, asks(s, cpu, 60, 100), bf::AsWithZero, 100); bf::Answer x = asks(s, cpu, 60, 100); CHECK(x.way == bf::Borrow && !x.second); bf::tell(s, c, x, bf::Borrow, 103); std::vector<int> at;
              for(int i = 1; i <= 90; i++){ x = asks(s, cpu, 60, 100); CHECK(x.second == (x.way == bf::Borrow)); if(x.second){ at.push_back(i); CHECK(x.lentMs > 1.01*x.zeroMs); } if(called) bf::compared(s, &x, 1, -1, false); bf::tell(s, c, x, bf::AsWithZero, 100); }
              CHECK(at.size() == (called ? 5u : 74u)); for(size_t i = 0; i < at.size(); i++) CHECK(at[i] == (called ? 17 + 16*(int)i : 17 + (int)i)); }
            // (always disturbed, beside another content of the sort that is told after each: nine times, as alone)
            { bf::State s; bf::tell(s, c, asks(s, cpu, 10, 100), bf::AsWithZero, 100); untilDue(s, cpu); int n = 0;
              for(; n < 200; n++){ const bf::Answer x = asks(s, cpu, 10, 100); if(!x.due) break; bf::compared(s, &x, 1, 150, true); const bf::Answer y = asks(s, cpu, 400, 200); CHECK(y.way == bf::AsWithZero && y.sort == x.sort && y.sameZero != x.sameZero); bf::compared(s, &y, 1, -1, false); bf::tell(s, c, y, bf::AsWithZero, 200); }
              CHECK(n == 9 && asks(s, cpu, 10, 100).way == bf::Borrow); }
            // (disturbed and failed by turns: the same)
            { bf::State s; untilDue(s, cpu); int n = 0; for(; n < 200; n++){ const bf::Answer x = asks(s, cpu, 10, 100); if(!x.due) break; bf::compared(s, &x, 1, 150, true); const bf::Answer y = asks(s, cpu, 10, 100); if(y.due) bf::compared(s, &y, 1, -1, false); } CHECK(n == 9 && asks(s, cpu, 10, 100).way == bf::Borrow); }
            // (a read exactly at a border of the sizes, or one byte above it, offered in 1 to 64 rounds: one sort. And its comparison, told for one of the offers, was made for all)
            for(const double bytes : {25e6, 1e8, 4e8}) for(const int more : {0, 1}) for(const bool work : {false, true}){ const double all = bytes + more; bf::Work w; w.known = true; w.frames = 64; w.decoded = (uint64_t)all; w.stored = w.decoded/2; w.literals = w.decoded/4; w.sequences = w.decoded/64;
              bf::State s; bf::Batch m[64]; const auto in = [&](const int rounds){ bf::Batch &r = m[rounds - 1]; r.decoded = all/rounds; r.stored = r.decoded/2; r.frames = 64./rounds; r.units = r.frames; r.times = rounds; bf::Question p; p.own.batches = &r; p.own.count = 1; p.lent = p.own; p.zeroOnCpu = cpu; p.cpus = 8;
                if(work) p.work = &w; else{ p.given.zeroMs = 100; p.given.zeroHostMs = 1; p.given.lentMs = 10; p.given.content = 3; p.given.measured = true; } return bf::ask(s, c, p); };
              const int one = in(1).sort; for(int r = 2; r <= 64; r++) CHECK(in(r).sort == one); CHECK(one % 4 == (bytes < 5e7 ? 0 : bytes < 2e8 ? 1 : 2) + more);
              if(!work){ for(int i = 0; i < 40 && !in(8).due; i++) bf::tell(s, c, in(i % 2 ? 8 : 11), bf::Borrow, 10); bf::Answer x[2] = {in(8), in(11)}; CHECK(x[0].due && x[1].due); bf::compared(s, x, 2, -1, false); bf::tell(s, c, x[1], bf::AsWithZero, 100); CHECK(in(8).way == bf::Borrow && in(11).way == bf::Borrow); } }
            // (reset, as in a child of fork(), and a new context: nothing of it left)
            { bf::State s, n; CHECK(words(s, true, true) == words(n, true, true)); untilDue(s, cpu); const bf::Answer x = asks(s, cpu, 10, 100); bf::compared(s, &x, 1, 40, false); CHECK(words(s, true, true) != words(n, true, true)); s.reset(); CHECK(words(s, true, true) == words(n, true, true)); CHECK(untilDue(s, cpu) == 4); }
        }
    }
    std::printf("%d checks, %d failed\n", done, bad);
    return bad != 0;
}
