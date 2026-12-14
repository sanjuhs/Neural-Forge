#include "stat.hpp"
#include <cassert>
#include <iostream>
#include <limits>

using namespace lab;
namespace {
void close(double a, double b) { assert(std::abs(a-b) < 3e-13); }

Dist checked(Predictor &p) {
    Dist d, again;
    p.predict(d);
    p.predict(again);
    assert(d==again);
    for (double q : d) assert(q>0 && q<1 && std::isfinite(q));
    close(std::accumulate(d.begin(),d.end(),0.),1.);
    return d;
}

void check_history(const std::string &name, const Dist &prior) {
    auto eager = make_stat(name,prior);
    auto lazy = make_stat(name,prior);
    eager->reset();
    eager->observe(0);
    auto start = checked(*eager);
    close(start[9],prior[9]);
    // Targets are revealed only by observe(). Querying every position and
    // observing the same prefix without intermediate queries must agree.
    for (int i=1; i<=820; ++i) {
        auto current = checked(*eager);
        if (i%23==0) assert(current==checked(*lazy));
        int target = i%4 ? ((i*13)%73)+1 : 2047;
        eager->observe(target);
        lazy->observe(target);
    }
    assert(checked(*eager)==checked(*lazy));
    assert(checked(*eager)[2047]>start[2047]);
    eager->reset();
    lazy->observe(0);
    assert(checked(*eager)==start);
    assert(checked(*lazy)==start);
    bool rejected=false;
    try { eager->observe(2048); } catch (const std::out_of_range&) {rejected=true;}
    assert(rejected && checked(*eager)==start);
    for (int i=0; i<500; ++i) {
        eager->observe(1);
        checked(*eager);
    }
    auto cost=stat_cost(name);
    assert(cost.cycles<42000 && cost.sram_bytes<=8272 && cost.rom_bytes<=9399);
}
}

int main() {
    Dist prior;
    prior.fill(1./2048.);
    for (const auto &name: stat_names()) check_history(name,prior);
    // Directly calculate the recursive PPM result without collapsing escape
    // paths. The only order-1 follower of 5 is 7.
    auto p=make_stat("ppm128",prior);
    p->observe(5); p->observe(7); p->observe(5);
    auto probs=checked(*p);
    const double escape0=180.+.625*3;
    const double escape1=6.+.625;
    for (int id=0; id<2048; ++id) {
        const double n0=(id==5 ? 2. : id==7 ? 1. : 0.);
        const double pp0=(n0+escape0*prior[id])/(3.+escape0);
        const double pp1=((id==7)+escape1*pp0)/(1.+escape1);
        close(probs[id],pp1);
    }
    // No PPM context may survive beyond the history capacity.
    auto p2=make_stat("ppm128",prior);
    for (int i=0; i<128; ++i) {
        p->observe(12+i);
        p2->observe(12+i);
    }
    assert(checked(*p)==checked(*p2));
    // The mixer weights remember outcomes even after ring eviction.
    auto m=make_stat("mix128",prior), m2=make_stat("mix128",prior);
    for (int i=0;i<128;++i) m->observe(77);
    for (int i=0;i<128;++i) {
        m->observe(i+1);
        m2->observe(i+1);
    }
    assert(checked(*m)!=checked(*m2));
    bool rejected=false;
    prior[0]=std::numeric_limits<double>::quiet_NaN();
    try { make_stat("mix384",prior); } catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    std::cout<<"Statistical predictor tests passed\n";
}
