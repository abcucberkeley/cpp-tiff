// Which cards the forecast of reads that may borrow (src/gpu/borrowforecast.h) takes for measured ones, by the clock that src/gpu/pricedclock.h tells it:
// each of the four its prices were taken on, as it names itself, and never a slice of one or another card. Needs no GPU
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include "gpu/lendkept.h"
namespace bf = cpptiff_forecast;
static int checks = 0, failed = 0;
#define CHECK(x) do{ checks++; if(!(x)){ failed++; if(failed < 20) std::printf("line %d: %s\n", __LINE__, #x); } }while(0)
static bool measured(const int m, const double g, const int n){ return bf::constantsFor(m, bf::pricedClock(m, g, n), false).measured; }
int main(){
    int n = 0;
    const bf::PricedCard* const c = bf::pricedCards(n);
    CHECK(n == 4);
    const struct { int m, kHz, sms; double table; } own[] = {{8, 2505000, 142, 2.715}, {8, 1410000, 108, 1.41}, {10, 1965000, 148, 1.965}, {7, 1455000, 80, 1.335}};
    for(const auto &o : own){
        const double g = bf::pricedClock(o.m, o.kHz/1e6, o.sms);
        const bf::Constants k = bf::constantsFor(o.m, g, false), t = bf::constantsFor(o.m, o.table, false);
        CHECK(g == o.table && k.measured && k.retry == 8 && k.batch == t.batch && k.further == t.further && k.unsureOnce == t.unsureOnce);
    }
    // (every other number of multiprocessors, as slices have, and one that could not be read)
    for(int i = 0; i < n; i++) for(int s = -1; s <= c[i].multiprocessors + 8; s++) if(s != c[i].multiprocessors){
        const double g = bf::pricedClock(c[i].computeMajor, c[i].named, s);
        CHECK(g > 0.1 && g < 10 && !measured(c[i].computeMajor, c[i].named, s));
    }
    // (other cards that name a clock beside a measured one)
    const struct { int m; double g; int s; } near[] = {{8, 2.52, 128}, {8, 2.61, 60}, {8, 1.44, 56}, {7, 1.38, 80}, {7, 1.53, 80}, {7, 1.597, 72}, {8, 2.505, 80}, {8, 2.505, 76}, {8, 1.41, 56}};
    for(const auto &x : near) CHECK(!measured(x.m, x.g, x.s));
    for(int m = 6; m <= 12; m++) for(int k = 100; k <= 700; k++) CHECK(!measured(m, k*0.005, 60));
    for(const double g : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 1e-9}) for(const int s : {0, -5, 80, 2147483647}) for(const int m : {-1, 0, 7, 8, 10}) CHECK(!measured(m, g, s));
    std::printf("forecast clock: %d checks, %d failed\n", checks, failed);
    return failed || checks < 4800;
}
