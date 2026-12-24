// The clock by which borrowforecast.h knows a card that its prices were measured on. Shared with cpp-zarr (its src/gpu holds the same three). Internal
// to the library (not installed)
#ifndef CPPTIFF_PRICEDCLOCK_H
#define CPPTIFF_PRICEDCLOCK_H
#include <algorithm>
#include <cmath>
// (hidden: the table below would be exported, as a unique symbol)
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif

namespace cpptiff_forecast {

// The cards whose prices were measured: what each names, its clock (CU_DEVICE_ATTRIBUTE_CLOCK_RATE/1e6, the same whatever it runs at now) and its
// multiprocessors (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT), and the clock in GHz that its times were taken at
struct PricedCard { int computeMajor; double named; int multiprocessors; double priced; };
inline const PricedCard* pricedCards(int &n){
    static const PricedCard cards[] = {
        {7, 1.455, 80, 1.335},   // TITAN V
        {8, 1.41, 108, 1.41},    // A100, 40 and 80 GB
        {8, 2.505, 142, 2.715},  // RTX 6000 Ada
        {10, 1.965, 148, 1.965}, // B200
    };
    n = (int)(sizeof(cards)/sizeof(cards[0]));
    return cards;
}
// The clock in GHz to tell a card's times with:
// 1. A measured card: the clock its prices were taken at.
// 2. A slice of one, with its clock and another number of multiprocessors: the clock it names, scaled by its share of the multiprocessors (half, where
//    their number could not be read).
// 3. Any other card: the clock it names, for borrowforecast.h's general prices.
// Only 1 counts as measured: borrowforecast.h takes a clock within 2 % of a priced one for a measured card's, so 2 and 3 are told 5 % lower, once or
// twice, where they lie within 3 % of one (80 of 142 multiprocessors at 2.505 come to 1.411; no card here names 1.335 or 2.715)
inline double pricedClock(const int computeMajor, const double named, const int multiprocessors){
    int n = 0;
    const PricedCard* const cards = pricedCards(n);
    const PricedCard* own = nullptr;
    for(const PricedCard* c = cards; c < cards+n && !own; c++) if(c->computeMajor == computeMajor && std::fabs(c->named-named) < 0.003) own = c;
    if(own && multiprocessors == own->multiprocessors) return own->priced;
    // (borrowforecast.h takes no clock of 0.1 or less, nor of 10 or more)
    if(!own && !(named > 0.11 && named < 10)) return named;
    double ghz = !own ? named : std::max(0.11, named*(multiprocessors > 0 ? (double)multiprocessors/own->multiprocessors : 0.5));
    for(int i = 0; i < n; i++) if(cards[i].computeMajor == computeMajor && std::fabs(cards[i].priced-ghz) < 0.03*ghz){ ghz *= 0.95; i = -1; }
    return ghz;
}

}  // namespace cpptiff_forecast
#ifndef _WIN32
#pragma GCC visibility pop
#endif
#endif
